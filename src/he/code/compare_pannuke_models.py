"""PanNuke held-out comparison: MicroAtlas-H&E against a same-recipe Cellpose-SAM.

revision_plan 4.5.8 keeps exactly one baseline for the H&E chapter. Both models
come out of train_pannuke_typed.py with the same seed, split, schedule and
inference settings, so the only difference is the initialisation checkpoint
(microatlas vs cpsam). This script loads both trained checkpoints, scores them
on the same 158 held-out patches and bootstraps over patches for the paired
difference -- a point estimate on 158 patches would overstate the precision.

AP is the MoNuSAC-style one already used by the training script: greedy IoU>0.5
matching, and a predicted nucleus only counts as a true positive when its
majority class equals the ground-truth class. Both models see the same patches,
the same flow_threshold (0.4) and cellprob_threshold (0); nothing is tuned per
model.

Usage
  python src/he/code/compare_pannuke_models.py \
      --microatlas src/he/data/pannuke_he/models/microatlas_he_pannuke5 \
      --cpsam src/he/data/pannuke_he/models/cpsam_he_pannuke5 [--boot 2000]

Outputs
  HE/result/pannuke_baseline_compare.csv    per-class and macro AP per model
  HE/result/pannuke_baseline_compare.json   paired bootstrap of the macro AP gap
  src/he/data/pannuke_he/<model>_val_perpatch.npz   raw tp/fp/fn, for re-analysis
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import tifffile
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_pannuke_typed as T  # noqa: E402

CLASS_NAMES = T.CLASS_NAMES
NCLASSES = T.NCLASSES


def val_pairs(seed=42, val_frac=0.02):
    """The exact split train_pannuke_typed.py used: same seed, same sort order."""
    pairs = T.list_pairs()
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(pairs))
    n_val = int(round(val_frac * len(perm)))
    return [pairs[i] for i in np.sort(perm[:n_val])]


def score_patch(true_masks, true_cls, pred_masks, pred_cls, iou_thr=0.5,
                nclasses=NCLASSES):
    """tp/fp/fn per class for one patch, after one-to-one IoU matching."""
    import fastremap
    from cellpose import metrics

    pred_masks = fastremap.renumber(np.asarray(pred_masks).astype(np.int64).squeeze())[0]
    true_masks = fastremap.renumber(np.asarray(true_masks).astype(np.int64).squeeze())[0]
    if pred_masks.max() == 0 or true_masks.max() == 0:
        return None
    tp, fp, fn = (np.zeros(nclasses) for _ in range(3))
    pcl = T.mask_majority_class(pred_masks, pred_cls, nclasses)
    tcl = T.mask_majority_class(true_masks, true_cls, nclasses)
    iou, pred_of_true = metrics.mask_ious(true_masks, pred_masks)
    ti = np.nonzero(iou >= iou_thr)[0]
    t = tcl[ti + 1]
    p = pcl[pred_of_true[ti]]
    for c in range(1, nclasses):
        n_tp = int(((t == c) & (p == c)).sum())
        tp[c] = n_tp
        fn[c] = int((tcl[1:] == c).sum()) - n_tp
        fp[c] = int((pcl[1:] == c).sum()) - n_tp
    return tp, fp, fn


def run_model(name, weights, init, pairs, device, bsize=256):
    """Score one checkpoint on `pairs`; returns per-patch tp/fp/fn."""
    from cellpose import models

    net = T.build_class_net(T.resolve_pretrained(init), device)
    net.load_model(weights, device=device)
    net.eval()
    model = models.CellposeModel(device=device, pretrained_model=T.resolve_pretrained(init))
    model.net = net

    out = np.zeros((len(pairs), 3, NCLASSES), dtype=np.int64)
    used = 0
    for k, (img_path, lbl_path) in enumerate(tqdm(pairs, desc=f"{name} eval", unit="img")):
        img = tifffile.imread(img_path)
        lbl = tifffile.imread(lbl_path)
        with torch.no_grad():
            masks_pred, _, logits = model.eval(
                [img], diameter=None, bsize=bsize, batch_size=1,
                flow_threshold=0.4, cellprob_threshold=0.)
        pred = np.asarray(masks_pred[0]).astype(np.int64).squeeze()
        logits = np.asarray(logits).squeeze()
        if pred.size == 0 or logits.ndim != 3:
            continue
        pred[logits.argmax(axis=-1) == 0] = 0    # a mask typed as background is not a nucleus
        scored = score_patch(lbl[0].astype(np.int64), lbl[1].astype(np.int64), pred,
                             logits.argmax(axis=-1))
        if scored is None:
            continue
        out[k] = np.stack(scored)
        used += 1
    print(f"  {name}: {used}/{len(pairs)} patches scored", flush=True)
    return out, used


def ap_from(tp, fp, fn):
    return tp / np.maximum(tp + fp + fn, 1)


def summarise(per_patch):
    """Pooled per-class AP and macro over the five nucleus classes."""
    tp, fp, fn = per_patch.sum(axis=0)
    ap = ap_from(tp, fp, fn)[1:]
    return ap, {"tp": tp[1:].tolist(), "fp": fp[1:].tolist(), "fn": fn[1:].tolist()}


def bootstrap_gap(a, b, boot=2000, seed=0):
    """Paired bootstrap of macro-AP difference a-b, resampling patches."""
    rng = np.random.default_rng(seed)
    n = a.shape[0]
    diffs = np.empty(boot)
    for i in range(boot):
        idx = rng.integers(0, n, n)
        diffs[i] = (ap_from(*a[idx].sum(axis=0)).mean()
                    - ap_from(*b[idx].sum(axis=0)).mean())
    return {"mean": float(diffs.mean()),
            "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)),
            "p_gap_le_0": float((diffs <= 0).mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--microatlas", default="src/he/data/pannuke_he/models/microatlas_he_pannuke5")
    ap.add_argument("--cpsam", default="src/he/data/pannuke_he/models/cpsam_he_pannuke5")
    ap.add_argument("--microatlas-init", default="microatlas")
    ap.add_argument("--cpsam-init", default="cpsam")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N patches (smoke)")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    pairs = val_pairs()
    if args.limit:
        pairs = pairs[:args.limit]
    print(f">>> {len(pairs)} held-out patches (seed 42, val_frac 0.02)", flush=True)

    res = {}
    for name, weights, init in (("microatlas", args.microatlas, args.microatlas_init),
                                ("cpsam", args.cpsam, args.cpsam_init)):
        if not Path(weights).is_file():
            raise SystemExit(f"missing checkpoint: {weights}")
        res[name], _ = run_model(name, weights, init, pairs, device)
        np.savez(Path(weights).with_name(f"{name}_val_perpatch.npz"), counts=res[name])

    out_dir = Path("HE/result")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = ["model,class,tp,fp,fn,ap"]
    ap_tab = {}
    for name, arr in res.items():
        ap_cls, raw = summarise(arr)
        ap_tab[name] = ap_cls
        for c, v, t, f, n in zip(CLASS_NAMES, ap_cls, raw["tp"], raw["fp"], raw["fn"]):
            rows.append(f"{name},{c},{t},{f},{n},{v:.4f}")
        rows.append(f"{name},macro,,, ,{ap_cls.mean():.4f}")
    (out_dir / "pannuke_baseline_compare.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    stats = {"n_patches": len(pairs),
             "ap_per_class": {k: dict(zip(CLASS_NAMES, np.round(v, 4).tolist()))
                              for k, v in ap_tab.items()},
             "ap_macro": {k: float(v.mean()) for k, v in ap_tab.items()}}
    stats["macro_gap_microatlas_minus_cpsam"] = bootstrap_gap(
        res["microatlas"], res["cpsam"], boot=args.boot) if args.boot else {}
    (out_dir / "pannuke_baseline_compare.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8")

    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
