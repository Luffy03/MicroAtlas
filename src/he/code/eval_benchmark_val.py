"""Score published PanNuke models on the exact 158-patch validation split.

The split is rebuilt from the same seed/val_frac the training script used, so the
patch list is identical to the one behind our 0.47 macro AP. No training happens
here: both baselines are loaded from weights that already sit on this machine.

Two caveats that belong with any number this prints:
  * the split is a 2% random slice of all three PanNuke folds, not a held-out
    fold, so a baseline whose weights saw a given fold is not zero-shot on it;
  * HoVer-Net emits a 164x164 map for a 256x256 input (46 px halo on each side).
    --window centre (default, and what every number reported so far used) crops
    ground truth to that window too, so the baseline is not penalised for the
    halo -- but on a dense cSCC tile that drops 54.9% of the nuclei. --window
    whole runs ceil(256/164)^2 overlapping forwards and stitches them with
    HoVer-Net's own boundary rule, so every pixel of the patch is scored. Our
    model and Hover-NeXt already return full-patch maps; for them 'whole' only
    means not throwing the ring away.

Scoring reuses train_pannuke_typed.match_counts: IoU>=0.5 one-to-one matching and
a nucleus counts as a true positive only when the class also matches.

Usage:
  python src/he/code/eval_benchmark_val.py \
      --model hovernet --gpu 0 [--limit 8]

  # NucSeg, whole-patch scoring, class names taken from the converter's json:
  python src/he/code/eval_benchmark_val.py --model hovernet --window whole \
      --flow-dir src/he/data/nucseg_typed/flows --img-dir src/he/data/raw/nucseg_tifs/train \
      --holdout-file src/he/data/nucseg_typed/cv5_folds.csv --fold 0 \
      --class-names src/he/data/nucseg_typed/flows/summary.json

--patch-set full drops the 2% restriction and scores every patch of one official
PanNuke fold (--fold becomes the selector rather than a sub-filter). That is the
setting needed for a zero-shot baseline number: HoVer-NeXt's published
pannuke_convnextv2_tiny_{1,2,3} checkpoints each train on a single official fold
(src/data_utils.py get_pannuke + PANNUKE_FOLDS = [[1,2],[0,2],[1,0]]), so _1 and _2
are both genuinely unseen-fold on fold_3. The json records which set was used.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
from scipy import ndimage as ndi
from skimage.morphology import remove_small_objects
from skimage.segmentation import watershed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_pannuke_typed import (FLOW_DIR, IMG_DIR, NCLASSES, list_pairs,
                                match_counts, resolve_class_names)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "result"

HOVERNET_PT = str(ROOT / "data" / "weights" / "hovernet_pannuke_torchscript_model.pt")
HOVER_REPO = str(ROOT / "external" / "hover_net")   # vendored training code
DEFAULT_OURS_WEIGHTS = str(ROOT / "data" / "pannuke_he" / "models" / "microatlas_he_pannuke5")
HALO = 46          # HoVer-Net crops this much per side, 256 -> 164
NP_THRESH = 0.5    # official nuclei-probability threshold
MIN_AREA = 10
MAX_AREA = 10000


def val_pairs(flow_dir=FLOW_DIR, img_dir=IMG_DIR, seed=42, val_frac=0.02):
    """Rebuild the training script's 2% validation slice (same seed, same order)."""
    pairs = list_pairs(flow_dir, img_dir)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(pairs))
    n_val = int(round(val_frac * len(perm)))
    return [pairs[i] for i in np.sort(perm[:n_val])]


def proc_np_hv(np_prob, hv_map):
    """Official HoVer-Net instance post-processing (ported from vqdang/hover_net)."""
    h_dir_raw = hv_map[0].astype(np.float32)
    v_dir_raw = hv_map[1].astype(np.float32)

    blb = np.array(np_prob >= NP_THRESH, dtype=np.int32)
    blb = ndi.label(blb)[0]
    blb = remove_small_objects(blb, min_size=MIN_AREA)
    blb[blb > 0] = 1

    h_dir = cv2.normalize(h_dir_raw, None, alpha=0, beta=1,
                          norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    v_dir = cv2.normalize(v_dir_raw, None, alpha=0, beta=1,
                          norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    sobelh = cv2.Sobel(h_dir, cv2.CV_64F, 1, 0, ksize=21)
    sobelv = cv2.Sobel(v_dir, cv2.CV_64F, 0, 1, ksize=21)
    sobelh = 1 - cv2.normalize(sobelh, None, alpha=0, beta=1,
                               norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    sobelv = 1 - cv2.normalize(sobelv, None, alpha=0, beta=1,
                               norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)

    overall = np.maximum(sobelh, sobelv)
    overall = overall - (1 - blb)
    overall[overall < 0] = 0
    dist = (1.0 - overall) * blb
    dist = -cv2.GaussianBlur(dist, (3, 3), 0)

    overall = np.array(overall >= 0.4, dtype=np.int32)
    marker = blb - overall
    marker[marker < 0] = 0
    marker = ndi.binary_fill_holes(marker).astype("uint8")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    marker = cv2.morphologyEx(marker, cv2.MORPH_OPEN, kernel)
    marker = ndi.label(marker)[0]
    marker = remove_small_objects(marker, min_size=MIN_AREA)
    return watershed(dist, markers=marker, mask=blb)


def hovernet_maps(model, img, device):
    """One forward pass: RGB uint8 -> (instance, class) at the output size.

    The traced graph crops 46 px off every side, so a 256x256 input yields
    164x164. Nothing here reclaims that ring; that is the caller's job.
    """
    x = torch.from_numpy(img.transpose(2, 0, 1)[None].astype(np.float32)).to(device)
    with torch.no_grad():
        out = model(x)
    np_out = out["np"][0].cpu().numpy()
    hv_pred = out["hv"][0].cpu().numpy()
    tp_pred = out["tp"][0].cpu().numpy()

    e = np.exp(np_out - np_out.max(0, keepdims=True))
    np_prob = (e / e.sum(0, keepdims=True))[1]
    inst = proc_np_hv(np_prob, hv_pred).astype(np.int32)

    # drop implausible sizes, then keep per-instance majority class
    ids, counts = np.unique(inst, return_counts=True)
    drop = (ids > 0) & ((counts < MIN_AREA) | (counts > MAX_AREA))
    if drop.any():
        inst[np.isin(inst, ids[drop])] = 0

    type_map = tp_pred.argmax(0).astype(np.int32)
    type_map[inst == 0] = 0
    if inst.max() > 0:
        cls = np.zeros(int(inst.max()) + 1, dtype=np.int32)
        keys = inst[inst > 0] * (NCLASSES + 1) + type_map[inst > 0]
        cnt = np.bincount(keys, minlength=(inst.max() + 1) * (NCLASSES + 1))
        cnt = cnt.reshape(inst.max() + 1, NCLASSES + 1)
        cls[:] = cnt.argmax(axis=1)
        cls[0] = 0
        inst_cls = cls[inst]
    else:
        inst_cls = np.zeros_like(inst)
    return inst, inst_cls


def tile_origins(side, win):
    """Evenly spaced window origins whose centres cover [0, side) with no gap."""
    n = max(1, -(-side // win))
    if n == 1:
        return [0]
    step = (side - win) / (n - 1)
    out = [int(round(k * step)) for k in range(n)]
    if out[-1] + win < side:
        raise SystemExit(f"{n} windows of {win} px cannot cover {side} px")
    return out


def stitch_windows(preds, win, side):
    """Merge overlapping window predictions using HoVer-Net's own rule.

    Ported from hover_net/infer/wsi.py (post_proc_fixing_tile_callback). When a
    window writes over a region that already carries nuclei, those touching the
    region's 1 px border stay as they are -- they are split by the region edge, so
    no window holds them whole -- while every other old nucleus inside the region
    is dropped and replaced by what the new window predicts, and any new nucleus
    landing on a kept one is discarded. A nucleus therefore comes from a window
    that sees it complete whenever one does. Later windows own the overlap, so the
    result is order dependent but deterministic -- and, as in the original, a
    nucleus only the earlier window found can still be deleted by the later one.
    Real nuclei are safe here: every nucleus whose x and y extent both fit inside
    one 164 px region is held whole by some window, and the tile's 47,498 nuclei
    have a p95 area of 1,288 px (~40 px across).

    `preds`: (instance, class, origin_y, origin_x) per window, the two maps being
    win x win and already in full-patch coordinates once placed at the origin.
    """
    from fastremap import renumber

    comp_i = np.zeros((side, side), dtype=np.int32)
    comp_c = np.zeros((side, side), dtype=np.int32)
    next_id = 1
    for inst_w, cls_w, oy, ox in preds:
        sl = (slice(oy, oy + win), slice(ox, ox + win))
        cur_i, cur_c = comp_i[sl].copy(), comp_c[sl].copy()
        edge = np.concatenate([cur_i[[0, -1], :].ravel(), cur_i[:, [0, -1]].ravel()])
        keep = {int(v) for v in np.unique(edge)} - {0}
        inner = [int(v) for v in np.unique(cur_i) if v and int(v) not in keep]
        if inner:
            gone = np.isin(cur_i, inner)
            cur_i[gone] = 0
            cur_c[gone] = 0
        seen = {int(v) for v in np.unique(inst_w[cur_i > 0])} - {0}
        for old in np.unique(inst_w):
            if old == 0 or int(old) in seen:
                continue
            m = inst_w == old
            cur_i[m] = next_id
            cur_c[m] = cls_w[m]
            next_id += 1
        comp_i[sl], comp_c[sl] = cur_i, cur_c
    # replacing an old nucleus by a new one leaves gaps in the id sequence, and
    # every scorer downstream assumes contiguous 1..N
    return renumber(comp_i, in_place=True)[0], comp_c


def predict_hovernet(model, img, device, window="centre", pad_mode="reflect"):
    """RGB uint8 patch -> (instance, class) maps in full patch coordinates."""
    side = img.shape[0]
    win = side - 2 * HALO
    if window == "centre":
        inst, inst_cls = hovernet_maps(model, img, device)
        if inst.shape != (win, win):
            raise SystemExit(f"HoVer-Net gave {inst.shape} for a {side} input, expected "
                             f"{win}x{win}: HALO ({HALO}) is wrong for these weights")
        full_inst = np.zeros((side, side), dtype=np.int32)
        full_cls = np.zeros((side, side), dtype=np.int32)
        full_inst[HALO:HALO + win, HALO:HALO + win] = inst
        full_cls[HALO:HALO + win, HALO:HALO + win] = inst_cls
        return full_inst, full_cls

    # sliding: invent HALO px of context on each side (there is no neighbouring
    # tile to borrow at scoring time) so that successive 164 px centres reach the
    # patch border, then stitch the overlapping windows
    pad = np.pad(img, ((HALO, HALO), (HALO, HALO), (0, 0)),
                 mode="constant" if pad_mode == "zero" else pad_mode)
    origins = tile_origins(side, win)
    preds = []
    for oy in origins:
        for ox in origins:
            inst, inst_cls = hovernet_maps(model, pad[oy:oy + side, ox:ox + side], device)
            if inst.shape != (win, win):
                raise SystemExit(f"window output {inst.shape} != {win}x{win}: "
                                 f"these weights do not crop by exactly {HALO} px")
            preds.append((inst, inst_cls, oy, ox))
    return stitch_windows(preds, win, side)


def predict_hovernext(pred_root, stem):
    """Read one post-processed Hover-NeXt result (instance mask + class table)."""
    import zarr

    d = Path(pred_root) / stem
    if not (d / "pinst_pp.zip").exists():
        return None
    inst = np.asarray(zarr.open(str(d / "pinst_pp.zip"), mode="r")[0]).astype(np.int32)
    meta = json.loads((d / "class_inst.json").read_text())
    lut = np.zeros(int(inst.max()) + 1, dtype=np.int32)
    for inst_id, val in meta.items():
        lut[int(inst_id)] = int(val[0])
    return inst, lut[inst]


def predict_ours(model, img, diameter=None):
    """Same call the training script scored with, minus the size filters."""
    from fastremap import renumber

    masks_pred, _, styles = model.eval(
        [img], diameter=diameter, bsize=256, batch_size=1,
        flow_threshold=0.4, cellprob_threshold=0.0,
    )
    pred = np.asarray(masks_pred[0]).astype(np.int64).squeeze()
    logits = np.asarray(styles).squeeze()
    if pred.size == 0 or logits.ndim != 3:
        return None
    cls = logits.argmax(axis=-1)
    if cls.shape != pred.shape:          # diameter > diam_mean shrinks the input
        import cv2
        cls = cv2.resize(cls.astype(np.uint8), (pred.shape[1], pred.shape[0]),
                         interpolation=cv2.INTER_NEAREST)
    pred[cls == 0] = 0
    pred = renumber(pred)[0].astype(np.int64)
    return pred, cls


def load_ours(weights, device, pretrained_name="microatlas"):
    """Rebuild the 9-channel net, then drop the trained weights into it.

    The architecture comes from build_class_net, so a checkpoint trained by
    train_pannuke_typed.py has to match it key for key: `strict=False` would just
    warn and keep the freshly initialised head, which scores as a plausible-looking
    but meaningless AP. Any leftover key is therefore fatal.

    `pretrained_name` picks which backbone the wrapper (diam_mean, normalize) is
    built from -- "microatlas" for PanNuke/nuc50_microatlas runs, "cpsam" for the
    cpsam fine-tunes -- while the state_dict loaded from `weights` always overrides
    every parameter, so this only affects inference-time settings.
    """
    from cellpose import models

    from train_pannuke_typed import build_class_net, resolve_pretrained

    pretrained = resolve_pretrained(pretrained_name)
    net = build_class_net(pretrained, device)
    state = torch.load(weights, map_location=device)
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(
            f"{weights} does not fit the typed net: "
            f"{len(missing)} keys missing (e.g. {missing[:3]}), "
            f"{len(unexpected)} unexpected (e.g. {unexpected[:3]}) -- refusing to score "
            f"a network whose head silently stayed at initialisation")
    net.eval()
    model = models.CellposeModel(device=device, pretrained_model=pretrained)
    model.net = net
    return model


def load_hovernet(weights, device):
    """HoVer-Net in eager mode, so a checkpoint we trained can be scored.

    The released PanNuke weights are only shipped as a torchscript trace, which
    cannot be fine-tuned, and `run_train.py` saves its own checkpoints as `.tar`
    holding a plain state_dict under "desc" -- wrapped in DataParallel, so every
    key carries a `module.` prefix.  Feeding those weights back through the
    trace is not possible, hence this builder.  The forward output is the same
    NCHW {np, hv, tp} dict the trace returns, so hovernet_maps() is unchanged.
    """
    if HOVER_REPO not in sys.path:
        sys.path.insert(0, HOVER_REPO)
    from models.hovernet.net_desc import create_model

    state = torch.load(weights, map_location=device, weights_only=False)["desc"]
    if all(k.startswith("module.") for k in state):
        state = {".".join(k.split(".")[1:]): v for k, v in state.items()}
    net = create_model(input_ch=3, nr_types=NCLASSES, freeze=False, mode="fast")
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(
            f"{weights} does not fit HoVer-Net fast/nr_types={NCLASSES}: "
            f"{len(missing)} keys missing (e.g. {missing[:3]}), "
            f"{len(unexpected)} unexpected (e.g. {unexpected[:3]}) -- refusing to "
            f"score a network that partly stayed at initialisation")
    return net.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hovernet",
                    choices=["hovernet", "hovernext", "ours", "cpsam"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="only score the first N patches")
    ap.add_argument("--fold", type=int, default=-1,
                    help="score only one fold: 1/2/3 for the official PanNuke folds, "
                         "0-4 for the NucSeg cv5_folds.csv; -1 = no filter")
    ap.add_argument("--patch-set", default="val", choices=["val", "full"],
                    help="val = the 158-patch 2% split (default); full = every patch "
                         "in the fold named by --fold (combine with a checkpoint that "
                         "never trained on it)")
    ap.add_argument("--flow-dir", default=str(FLOW_DIR),
                    help="typed label directory; src/he/data/nucseg_typed/flows for NucSeg")
    ap.add_argument("--img-dir", default=str(IMG_DIR),
                    help="RGB patch directory; src/he/data/raw/nucseg_tifs/train for NucSeg")
    ap.add_argument("--holdout-file", default="",
                    help="CSV with stem,fold (make_pannuke_cv5_folds.py or "
                         "make_nucseg_cv5_folds.py); --fold then picks patches by stem "
                         "instead of by the PanNuke '_foldN_' filename tag")
    ap.add_argument("--class-names", default="",
                    help="labels for the 5 nucleus classes in the reported json, same as the "
                         "trainer: a comma list or a json carrying them "
                         "(src/he/data/nucseg_typed/flows/summary.json); empty = PanNuke names")
    ap.add_argument("--window", default="centre", choices=["centre", "whole"],
                    help="centre = the historical 164x164 middle of each patch with ground "
                         "truth cropped the same way; whole = score every pixel, for HoVer-Net "
                         "by sliding overlapping windows and stitching them with its own rule")
    ap.add_argument("--pad-mode", default="reflect", choices=["reflect", "edge", "zero"],
                    help="whole only: how the 46 px of context outside the patch is invented")
    ap.add_argument("--pred-root", default=str(ROOT / "result" / "hovernext_val"),
                    help="Hover-NeXt output root (one sub-dir per patch)")
    ap.add_argument("--weights", default=None,
                    help="ours: typed checkpoint; hovernet: a .tar trained here "
                         "(omit it to use the released PanNuke torchscript)")
    ap.add_argument("--out", default=str(OUT_DIR / "benchmark_val_hovernet.json"))
    ap.add_argument("--diameter", type=float, default=None,
                    help="ours only: override the nucleus size handed to cellpose "
                         "(None = diam_mean 30, i.e. what training used)")
    ap.add_argument("--tf32", action="store_true",
                    help="enable TF32 matmul (torch defaults to off in 2.3)")
    args = ap.parse_args()
    if args.patch_set == "full" and args.fold < 0:
        raise SystemExit("--patch-set full needs --fold; scoring every fold at once would "
                         "mix seen-fold and unseen-fold patches into one AP")

    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(">>> TF32 enabled", flush=True)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    names = resolve_class_names(args.class_names)
    pairs = (val_pairs(args.flow_dir, args.img_dir) if args.patch_set == "val"
             else list_pairs(args.flow_dir, args.img_dir))
    if args.holdout_file:
        if args.fold < 0:
            raise SystemExit("--holdout-file needs --fold")
        fold_of = {}
        with open(args.holdout_file) as f:
            for row in csv.DictReader(f):
                fold_of[row["stem"]] = int(row["fold"])

        def stem_of(pair):
            return Path(pair[1]).name.replace("_flows_typed.tif", "")

        unknown = [p for p in pairs if stem_of(p) not in fold_of]
        if unknown:
            raise SystemExit(f"{len(unknown)} patches missing from {args.holdout_file}")
        pairs = [p for p in pairs if fold_of[stem_of(p)] == args.fold]
    elif args.fold >= 0:
        pairs = [p for p in pairs if f"_fold{args.fold}_" in Path(p[0]).name]
    if args.limit:
        pairs = pairs[: args.limit]
    print(f">>> {len(pairs)} patches on {device}, scoring the {args.window} window "
          f"({len(names)} classes: {','.join(names)})", flush=True)

    model = None
    weights_note = args.weights
    if args.model == "hovernet":
        if args.weights:
            model = load_hovernet(args.weights, device)
            print(f">>> HoVer-Net (eager, trained here) loaded from {args.weights}",
                  flush=True)
        else:
            model = torch.jit.load(HOVERNET_PT).to(device).eval()
            weights_note = HOVERNET_PT
            print(">>> HoVer-Net torchscript loaded", flush=True)
    elif args.model in ("ours", "cpsam"):
        if not args.weights:
            raise SystemExit(f"--model {args.model} needs --weights (typed checkpoint)")
        model = load_ours(args.weights, device,
                          pretrained_name="cpsam" if args.model == "cpsam" else "microatlas")
        weights_note = args.weights
        print(f">>> {args.model} weights loaded from {weights_note}", flush=True)

    tp, fp, fn = (np.zeros(NCLASSES) for _ in range(3))
    n_used = n_failed = 0
    n_gt = n_pred = 0
    side = 0
    t0 = time.time()
    for k, (img_path, flow_path) in enumerate(pairs):
        img = tifffile.imread(img_path)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        img = img[..., :3]
        lbl = tifffile.imread(flow_path)
        true_inst = lbl[0].astype(np.int32)
        true_cls = lbl[1].astype(np.int32)
        side = true_inst.shape[0]

        if args.model == "hovernet":
            pred_inst, pred_cls = predict_hovernet(model, img, device, args.window,
                                                   args.pad_mode)
        elif args.model == "hovernext":
            out = predict_hovernext(args.pred_root, Path(img_path).stem)
            if out is None:
                n_failed += 1
                continue
            pred_inst, pred_cls = out
        else:
            out = predict_ours(model, img, args.diameter)
            if out is None:
                n_failed += 1
                continue
            pred_inst, pred_cls = out
        pred_inst = pred_inst.astype(np.int32)
        pred_cls = pred_cls.astype(np.int32)

        if args.window == "centre":
            # score only the common centre window (HoVer-Net has no halo prediction)
            s = side - 2 * HALO
            ti = true_inst[HALO:HALO + s, HALO:HALO + s]
            tc = true_cls[HALO:HALO + s, HALO:HALO + s]
            pi = pred_inst[HALO:HALO + s, HALO:HALO + s]
            pc = pred_cls[HALO:HALO + s, HALO:HALO + s]
        else:
            ti, tc = true_inst, true_cls
            pi, pc = pred_inst, pred_cls
        if pi.shape != ti.shape:
            print(f"  !! {Path(img_path).stem}: prediction {pi.shape} != ground truth "
                  f"{ti.shape}, skipped", flush=True)
            n_failed += 1
            continue

        if ti.max() == 0 or pi.max() == 0:
            n_failed += 1
        else:
            tp0, fp0, fn0 = match_counts(ti, tc, pi, pc)
            tp += tp0
            fp += fp0
            fn += fn0
            n_used += 1
            n_gt += len(np.unique(ti)) - 1
            n_pred += len(np.unique(pi)) - 1
        if (k + 1) % 20 == 0:
            print(f"  {k+1}/{len(pairs)}  {time.time()-t0:.0f}s", flush=True)

    apre = tp / np.maximum(tp + fp + fn, 1)
    if args.window == "centre":
        window_desc = f"centre {side - 2*HALO}x{side - 2*HALO} of {side}x{side}"
    elif args.model == "hovernet":
        window_desc = (f"whole {side}x{side} = {len(tile_origins(side, side - 2*HALO))}^2 "
                       f"sliding windows, halo {HALO}, pad {args.pad_mode}")
    else:
        window_desc = f"whole {side}x{side} (model already predicts the full patch)"
    scores = {
        "model": args.model,
        "patch_set": args.patch_set,
        "fold": args.fold if args.fold >= 0 else None,
        "class_names": names,
        "weights": (weights_note if args.model != "hovernext"
                    else args.pred_root),
        "n_patches": len(pairs),
        "n_patches_used": n_used,
        "n_patches_failed": n_failed,
        "n_gt_nuclei": int(n_gt),
        "n_pred_nuclei": int(n_pred),
        "eval_window": window_desc,
        "ap_per_class": dict(zip(names, np.round(apre[1:], 4).tolist())),
        "ap_macro": float(np.nanmean(apre[1:])),
        "tp": tp[1:].astype(int).tolist(),
        "fp": fp[1:].astype(int).tolist(),
        "fn": fn[1:].astype(int).tolist(),
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(scores, indent=2), flush=True)
    with open(args.out, "w") as f:
        json.dump(scores, f, indent=2)


if __name__ == "__main__":
    main()
