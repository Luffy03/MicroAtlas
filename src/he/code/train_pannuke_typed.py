"""Fine-tune MicroAtlas / Cellpose-SAM on PanNuke for joint segmentation + 5-class typing.

Adapted from paper/cpsam/semantic.py (the MoNuSAC segmentation + classification
recipe). The two pieces borrowed from there are

  * `initialize_class_net`: keep the pretrained flow / cellprob readout, add one
    output block per nucleus class (plus background) on top of it, so the network
    emits `nclasses` per-pixel class logits followed by the usual 3 cellpose maps.
  * `train.train_seg(..., class_weights=...)`: once the network output has more
    than 3 channels, `train.train_seg` adds `_loss_fn_class` (cross-entropy over
    the leading channels, weighted per class) to the flow / cellprob loss.

Differences from semantic.py, all forced by cellpose 4.0.8 or by PanNuke:
  * labels are the precomputed 5-channel flows from
    prepare_pannuke_typed_flows.py instead of being written by the conversion
    step, and data is passed as in-memory lists (the file branch of
    `train._get_batch` is disabled in this cellpose version).
  * class weights use configurable inverse-frequency modes; the MoNuSAC script
    used raw 1/p, which is available as `--class-weight-mode inv`.
  * optional per-class AP quality check after training (PanNuke has no
    "ambiguous" region, so `masks_bad` from the MoNuSAC evaluation is dropped).

Usage:
    python src/he/code/train_pannuke_typed.py --n-epochs 20 --batch-size 16 --gpu 1
"""

import argparse
import csv
import json
import logging
import time
from pathlib import Path

import fastremap
import numpy as np
import tifffile
import torch
from torch import nn
from tqdm import tqdm

from cellpose import metrics, models, vit_sam

import pannuke_trainer as train  # local copy of cellpose.train: constant LR by default
# (as in the published PanNuke runs), optional warmup+cosine, and a configurable
# validation interval (upstream ramps LR over a fixed 10 epochs and only scores the
# test set every 10th)

CLASS_NAMES = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]
NCLASSES = len(CLASS_NAMES) + 1  # + background, matching class ids 0..5

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data" / "raw" / "pannuke_tifs" / "train"
FLOW_DIR = ROOT / "data" / "pan_typed" / "flows"

train_logger = logging.getLogger("pannuke_typed")


def resolve_pretrained(name):
    """Accept a checkpoint path or a model name inside cellpose's model folder."""
    for cand in (Path(name).expanduser(), Path(models.MODEL_DIR) / name):
        if cand.is_file():
            return str(cand)
    if name == "cpsam":
        return models.cache_CPSAM_model_path()
    raise FileNotFoundError(f"checkpoint {name!r} not found (searched cwd and {models.MODEL_DIR})")


def build_class_net(pretrained, device, nclasses=NCLASSES):
    """MicroAtlas / Cellpose-SAM with an extra per-pixel class head.

    Output channels are ordered as [nclasses class logits][flowY, flowX, cellprob],
    which is what `train._loss_fn_class` (leading channels) and
    `train._loss_fn_seg` (last three channels) expect.
    """
    net = vit_sam.Transformer(rdrop=0.4).to(device)
    net.load_model(pretrained, device=device, strict=False)

    ps, nout = net.ps, net.nout
    w0 = net.out.weight.data.detach().clone()
    b0 = net.out.bias.data.detach().clone()
    net.out = nn.Conv2d(256, (nout + nclasses) * ps**2, kernel_size=1).to(device)

    # background block starts from the negated pretrained cellprob block,
    # every nucleus class block from the positive one
    cp_w = w0[(nout - 1) * ps**2:nout * ps**2]
    cp_b = b0[(nout - 1) * ps**2:nout * ps**2]
    net.out.weight.data[0:ps**2] = -0.5 * cp_w
    net.out.bias.data[0:ps**2] = cp_b.clone()
    for i in range(1, nclasses):
        net.out.weight.data[i * ps**2:(i + 1) * ps**2] = 0.5 * cp_w
        net.out.bias.data[i * ps**2:(i + 1) * ps**2] = cp_b.clone()
    # flows + cellprob readout stays pretrained
    net.out.weight.data[-nout * ps**2:] = w0
    net.out.bias.data[-nout * ps**2:] = b0

    net.W2 = nn.Parameter(
        torch.eye((nout + nclasses) * ps**2).reshape((nout + nclasses) * ps**2, nout + nclasses, ps, ps),
        requires_grad=False)
    net.to(device)
    return net


def resolve_class_names(spec):
    """Labels for the 5 nucleus classes, as handed to --class-names.

    Accepts a comma separated list ('granulocyte,lymphocyte,plasma,stromal,tumor')
    or the path of a json that carries them, so a NucSeg run can be labelled by
    pointing at the converter's own product
    (src/he/data/nucseg_typed/flows/summary.json, key "class_names") instead of
    retyping the list. Empty keeps the PanNuke defaults, so the flag not being set
    reproduces every number produced before it existed.
    """
    spec = (spec or "").strip()
    if not spec:
        return list(CLASS_NAMES)
    if spec.endswith(".json"):
        obj = json.loads(Path(spec).read_text())
        names = obj["class_names"] if isinstance(obj, dict) else obj
    else:
        names = [s.strip() for s in spec.split(",") if s.strip()]
    if len(names) != NCLASSES - 1:
        raise SystemExit(f"--class-names needs exactly {NCLASSES - 1} names, "
                         f"got {len(names)}: {names}")
    return [str(x) for x in names]


def list_pairs(flow_dir=FLOW_DIR, img_dir=IMG_DIR):
    """(image, typed flow labels) pairs, sorted by patch name."""
    pairs = []
    for flow_path in sorted(Path(flow_dir).glob("*_flows_typed.tif")):
        stem = flow_path.name.replace("_flows_typed.tif", "")
        img_path = Path(img_dir) / f"{stem}.tif"
        if img_path.exists():
            pairs.append((img_path, flow_path))
    return pairs


def load_pairs(pairs):
    imgs = [tifffile.imread(p[0]) for p in tqdm(pairs, desc="load images", unit="img")]
    lbls = [tifffile.imread(p[1]) for p in tqdm(pairs, desc="load labels", unit="img")]
    return imgs, lbls


def class_pixel_fractions(labels, nclasses=NCLASSES):
    counts = np.zeros(nclasses, dtype=np.int64)
    for lbl in labels:
        counts += np.bincount(lbl[1].astype(np.int64).ravel(), minlength=nclasses)
    return counts / max(counts.sum(), 1), counts


def make_class_weights(frac, mode):
    """Per-class cross-entropy weights from the training pixel fractions.

    Weights are indexed by the *target* class, so a class missing from the
    training split never contributes; it gets the median weight only to keep the
    printed vector readable.
    """
    if mode == "none":
        return None
    present = frac > 0
    p = np.clip(frac, 1e-6, None)
    if mode == "inv":  # exactly semantic.py: 1/p, every class contributes equally
        w = 1.0 / p
    elif mode == "inv_norm":  # same relative weights, overall loss scale ~1
        w = 1.0 / p
        w = w / w.mean()
    elif mode == "sqrt_inv":  # softer, keeps rare classes from dominating
        w = 1.0 / np.sqrt(p)
        w = w / w.mean()
    else:
        raise ValueError(f"unknown class weight mode {mode!r}")
    if present.any() and not present.all():
        w[~present] = np.median(w[present])
    return w.astype(np.float32)


def mask_majority_class(masks, cls, nclasses=NCLASSES):
    """Majority class id for every mask id; index 0 stays 0 (background)."""
    n = int(masks.max())
    out = np.zeros(n + 1, dtype=np.int64)
    if n == 0:
        return out
    fg = masks > 0
    keys = masks[fg].astype(np.int64) * (nclasses + 1) + cls[fg].astype(np.int64)
    counts = np.bincount(keys, minlength=(n + 1) * (nclasses + 1)).reshape(n + 1, nclasses + 1)
    out[:] = counts.argmax(axis=1)
    out[0] = 0
    return out


def match_counts(true_masks, true_cls, pred_masks, pred_cls, nclasses=NCLASSES, iou_thr=0.5):
    """Per-class tp/fp/fn after one-to-one IoU>thr matching, MoNuSAC style.

    A predicted nucleus counts as a true positive only when it is matched to a
    ground truth nucleus *and* carries the same class id.
    """
    tp, fp, fn = (np.zeros(nclasses) for _ in range(3))
    cid = mask_majority_class(pred_masks, pred_cls, nclasses)
    tid = mask_majority_class(true_masks, true_cls, nclasses)
    iou, pred_of_true = metrics.mask_ious(true_masks, pred_masks)
    ti = np.nonzero(iou >= iou_thr)[0]  # 0-based ground truth index
    tcl = tid[ti + 1]
    pcl = cid[pred_of_true[ti]]
    for c in range(1, nclasses):
        n_tp = int(((tcl == c) & (pcl == c)).sum())
        tp[c] = n_tp
        fn[c] = int((tid[1:] == c).sum()) - n_tp
        fp[c] = int((cid[1:] == c).sum()) - n_tp
    return tp, fp, fn


def evaluate(net, pretrained, pairs, n, seed, device, out_path, bsize=256,
             save_masks=True, class_names=None):
    """Per-class AP (tp / (tp+fp+fn)) on `n` random patches, MoNuSAC evaluation style.

    `class_names` only labels the reported json; the matching itself is name-agnostic
    and works on class ids 1..len(class_names), so a non-PanNuke dataset (e.g. the 5
    NucSeg types) is scored identically.

    With `save_masks` every patch scored here also gets its prediction written to
    `<out_path as *_masks.npz>`: instance masks, the per-pixel class map and a
    status code, one row per patch in `sel` order -- including the patches that
    contribute no counts, so the skipped ones can be re-examined offline without
    running the model again.
    """
    names = list(class_names) if class_names else CLASS_NAMES
    if len(names) + 1 != NCLASSES:
        raise SystemExit(f"--class-names needs exactly {NCLASSES - 1} names, got {len(names)}")
    model = models.CellposeModel(device=device, pretrained_model=pretrained)
    model.net = net
    net.eval()

    rng = np.random.RandomState(seed + 1)
    sel = rng.choice(len(pairs), size=min(n, len(pairs)), replace=False)
    tp, fp, fn = (np.zeros(NCLASSES) for _ in range(3))
    n_used = n_failed = 0
    # per-patch counts so two checkpoints can be compared patch by patch instead of
    # only through their pooled totals
    per_tp, per_fp, per_fn, per_stem = [], [], [], []
    # status: 0 scored, 1 model returned nothing, 2 no nucleus left after the
    # background filter, 3 ground truth has no nucleus
    records = []

    for k in tqdm(sel, desc="eval", unit="img"):
        img = tifffile.imread(pairs[k][0])
        lbl = tifffile.imread(pairs[k][1])
        with torch.no_grad():
            masks_pred, _, styles = model.eval([img], diameter=None, bsize=bsize, batch_size=1,
                                               flow_threshold=0.4, cellprob_threshold=0.)
        pred = np.asarray(masks_pred[0]).astype(np.int64).squeeze()
        logits = np.asarray(styles).squeeze()
        stem = Path(pairs[k][1]).name.replace("_flows_typed.tif", "")
        if pred.size == 0 or logits.ndim != 3:
            n_failed += 1
            records.append((stem, 1, np.zeros(lbl[0].shape, np.uint16),
                            np.zeros(lbl[0].shape, np.uint8)))
            continue
        # drop predicted masks whose pixels are typed as background
        cls = logits.argmax(axis=-1).astype(np.uint8)
        pred[cls == 0] = 0
        pred = fastremap.renumber(pred)[0].astype(np.int64)
        true = fastremap.renumber(lbl[0].astype(np.int64))[0]
        if pred.max() == 0 or true.max() == 0:
            n_failed += 1
            records.append((stem, 2 if pred.max() == 0 else 3,
                            pred.astype(np.uint16), cls))
            continue

        tp0, fp0, fn0 = match_counts(true, lbl[1], pred, logits.argmax(axis=-1))
        tp += tp0
        fp += fp0
        fn += fn0
        per_tp.append(tp0)
        per_fp.append(fp0)
        per_fn.append(fn0)
        per_stem.append(stem)
        records.append((stem, 0, pred.astype(np.uint16), cls))
        n_used += 1

    ap = tp / np.maximum(tp + fp + fn, 1)
    scores = {"n_patches_used": n_used, "n_patches_failed": n_failed,
              "ap_per_class": dict(zip(names, np.round(ap[1:], 4).tolist())),
              "ap_macro": float(np.nanmean(ap[1:]))}
    print(json.dumps(scores, indent=2), flush=True)
    np.save(out_path, {"ap": ap, "tp": tp, "fp": fp, "fn": fn, "class_names": names,
                       "patches": sel, "n_used": n_used, "n_failed": n_failed,
                       "per_tp": np.asarray(per_tp, dtype=np.int64),
                       "per_fp": np.asarray(per_fp, dtype=np.int64),
                       "per_fn": np.asarray(per_fn, dtype=np.int64),
                       "per_stem": np.asarray(per_stem, dtype=object)})
    if save_masks and records:
        mask_path = out_path.with_name(out_path.name.replace("_ap.npy", "_masks.npz"))
        np.savez_compressed(mask_path,
                            stems=np.asarray([r[0] for r in records], dtype=object),
                            status=np.asarray([r[1] for r in records], np.int8),
                            masks=np.stack([r[2] for r in records]),
                            classes=np.stack([r[3] for r in records]))
        train_logger.info(f">>> masks for {len(records)} patches saved to {mask_path}")
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flow-dir", default=str(FLOW_DIR))
    ap.add_argument("--img-dir", default=str(IMG_DIR))
    ap.add_argument("--pretrained", default="microatlas",
                    help="checkpoint path or name in the cellpose model folder ('cpsam' also works)")
    ap.add_argument("--save-path", default=str(ROOT / "data" / "pannuke_he"))
    ap.add_argument("--model-name", default="microatlas_he_pannuke5")
    ap.add_argument("--n-epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16,
                    help="4 fits a 24 GB card (measured 17 GiB on a 3090) and is the "
                         "value every PanNuke arm in this repo used; 16 needs an 80 GB one")
    ap.add_argument("--learning-rate", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--lr-schedule", default="constant", choices=["constant", "warmup_cosine"],
                    help="constant = the PanNuke recipe in this repo; warmup_cosine = linear "
                         "ramp over the first 10%% of epochs then cosine decay to 0")
    ap.add_argument("--class-weight-mode", default="inv",
                    choices=["inv", "inv_norm", "sqrt_inv", "none"],
                    help="inv = semantic.py 1/p (each class contributes equally, class term lands "
                         "~6x the segmentation term); inv_norm = same ratios scaled to mean 1; "
                         "sqrt_inv = softer; none = plain cross-entropy")
    ap.add_argument("--val-frac", type=float, default=0.02,
                    help="fraction of patches held out for test loss and the AP check")
    ap.add_argument("--max-train", type=int, default=0, help="0 = all patches (debug/smoke runs)")
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--save-each", action="store_true",
                    help="write a separate checkpoint every --save-every epochs instead of "
                         "overwriting, so the weights behind each point of the loss curve "
                         "stay on disk")
    ap.add_argument("--val-every", type=int, default=1,
                    help="epochs between test-loss evaluations (1 = every epoch, needed "
                         "to read the curve for early stopping)")
    ap.add_argument("--nimg-per-epoch", type=int, default=0, help="0 = all training patches")
    ap.add_argument("--eval-n", type=int, default=0, help="patches for the per-class AP check, 0 = skip")
    ap.add_argument("--no-save-masks", action="store_true",
                    help="do not write the per-patch mask stack next to the *_ap.npy")
    ap.add_argument("--freeze-trunk", action="store_true",
                    help="train only the output head (net.out); the backbone stays frozen")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout-file", default="",
                    help="CSV from make_pannuke_cv5_folds.py (stem,tissue,fold); with "
                         "--holdout-fold it removes that fold from training and uses it "
                         "as the evaluation set, so each run is one CV repetition")
    ap.add_argument("--holdout-fold", type=int, default=-1)
    ap.add_argument("--class-names", default="",
                    help="labels for the 5 nucleus classes in the reported json: either a "
                         "comma separated list ('granulocyte,lymphocyte,plasma,stromal,tumor') "
                         "or a json carrying them ('src/he/data/nucseg_typed/flows/summary.json'); "
                         "empty keeps the PanNuke names (default)")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    save_path = Path(args.save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    log_path = save_path / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.model_name}.log"
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)],
                        force=True)

    pairs = list_pairs(args.flow_dir, args.img_dir)
    if not pairs:
        raise SystemExit(f"no typed flow labels in {args.flow_dir}; "
                         f"run src/he/code/prepare_pannuke_typed_flows.py first")
    holdout_pairs = []
    if args.holdout_file:
        if args.holdout_fold < 0:
            raise SystemExit("--holdout-file needs --holdout-fold")
        fold_of = {}
        with open(args.holdout_file) as f:
            for row in csv.DictReader(f):
                fold_of[row["stem"]] = int(row["fold"])
        def _stem(pair):
            return Path(pair[1]).name.replace("_flows_typed.tif", "")
        unknown = [p for p in pairs if _stem(p) not in fold_of]
        if unknown:
            raise SystemExit(f"{len(unknown)} patches missing from {args.holdout_file}")
        holdout_pairs = [p for p in pairs if fold_of[_stem(p)] == args.holdout_fold]
        pairs = [p for p in pairs if fold_of[_stem(p)] != args.holdout_fold]
        if not holdout_pairs:
            raise SystemExit(f"holdout fold {args.holdout_fold} is empty")
        train_logger.info(f">>> holdout fold {args.holdout_fold}: "
                          f"{len(holdout_pairs)} test patches kept out of training")
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(pairs))
    if args.max_train:
        perm = perm[:args.max_train]
    n_val = int(round(args.val_frac * len(perm)))
    val_pairs = [pairs[i] for i in np.sort(perm[:n_val])]
    train_pairs = [pairs[i] for i in np.sort(perm[n_val:])]
    train_logger.info(f">>> {len(train_pairs)} train / {len(val_pairs)} val patches "
                      f"(from {len(pairs)} typed patches in {args.flow_dir})")

    train_imgs, train_labels = load_pairs(train_pairs)
    val_imgs, val_labels = load_pairs(val_pairs) if val_pairs else (None, None)

    names = resolve_class_names(args.class_names)
    frac, counts = class_pixel_fractions(train_labels)
    weights = make_class_weights(frac, args.class_weight_mode)
    train_logger.info(">>> class pixel fractions: " +
                      json.dumps({n: round(float(f), 5) for n, f in zip(["background"] + names, frac)}))
    train_logger.info(f">>> class weights ({args.class_weight_mode}): {weights}")

    pretrained = resolve_pretrained(args.pretrained)
    train_logger.info(f">>> initialising from {pretrained}")
    net = build_class_net(pretrained, device)
    if args.freeze_trunk:
        # every epoch the trainer calls net.train(), which also turns on the
        # random depth drop; a frozen backbone cannot adapt to that, so the head
        # would be fitted on half-length features and evaluated on the full net
        net.rdrop = 0.
        for name, p in net.named_parameters():
            p.requires_grad = name.startswith("out.")
        n_all = sum(p.numel() for p in net.parameters())
        n_fit = sum(p.numel() for p in net.parameters() if p.requires_grad)
        train_logger.info(f">>> trunk frozen, training {n_fit:,} of {n_all:,} params "
                          f"({100 * n_fit / n_all:.3f}%)")

    filename, train_losses, test_losses = train.train_seg(
        net, train_data=train_imgs, train_labels=train_labels,
        test_data=val_imgs, test_labels=val_labels,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        batch_size=args.batch_size, n_epochs=args.n_epochs,
        save_path=save_path, save_every=args.save_every, save_each=args.save_each,
        val_every=args.val_every, lr_schedule=args.lr_schedule,
        bsize=256, rescale=False, scale_range=0.5,
        nimg_per_epoch=args.nimg_per_epoch or None,
        nimg_test_per_epoch=len(val_pairs) or None,
        min_train_masks=0,  # keep patches without nuclei, they teach the background class
        model_name=args.model_name, class_weights=weights)

    np.savetxt(save_path / f"{args.model_name}_losses.csv",
               np.stack([np.arange(args.n_epochs), train_losses, test_losses], axis=1),
               delimiter=",", header="epoch,train_loss,test_loss", comments="")
    train_logger.info(f">>> model saved to {filename}")

    if args.eval_n or holdout_pairs:
        eval_pairs = holdout_pairs or val_pairs or pairs
        n_eval = args.eval_n or len(eval_pairs)
        evaluate(net, pretrained, eval_pairs, n_eval, args.seed, device,
                 save_path / f"{args.model_name}_ap.npy",
                 save_masks=not args.no_save_masks, class_names=names)


if __name__ == "__main__":
    main()
