"""Convert the same NucSeg patches into the layout Hover-NeXt trains on.

Hover-NeXt's loader (`src/data_utils.py:get_pannuke`) does not look at one file
per patch the way HoVer-Net does.  It memory-maps three *stacked* arrays per
folder and indexes rows of them::

    <data_path>/images/fold{i}/images.npy   (N, 256, 256, 3) uint8
    <data_path>/images/fold{i}/types.npy    (N,)             int   (loaded, unused)
    <data_path>/masks/fold{i}/labels.npy    (N, 256, 256, 2) int   [instance, class]

so a "dataset" here is one big array per split, not a directory of patches.
Our typed flows are `<stem>_flows_typed.tif` with channels
    [instance labels, class map (0=background, 1..5 types), foreground, flowY, flowX]
and the patches are already 256x256, which is exactly what the loader wants --
no cropping, no class remapping.

The vendor code only knows PanNuke's three folds, so each of our five folds gets
its own private tree and plays the trick that `fold = 1` in a toml already
resolves to "train from images/fold1, validate on images/fold2":

    fold{k}/images+_masks/fold1  <- this fold's TRAIN patches
    fold{k}/images+_masks/fold2  <- this fold's VALID patches
    fold{k}/images+_masks/fold3  <- empty arrays (the loader loads, never reads)

The train/valid membership is not re-derived here: `split_fold` is imported
from convert_nucseg_to_hover.py, so the HoVer-NeXt arm cannot drift away from
the HoVer-Net arm and our own arm, which used the same rule.  Each stacked
array also gets a `stems.txt` sidecar recording row order, and `--selfcheck`
reads the data back through the vendor loader and diffs it against the tif
files by name.

Usage:
  # convert all five folds
  python src/he/code/convert_nucseg_to_next.py

  # one fold, then verify it against the vendor loader and the HoVer-Net arm
  ... --folds 0 --selfcheck 6
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

# shared with the HoVer-Net arm on purpose -- the fold split must not drift
from convert_nucseg_to_hover import (  # noqa: E402
    CLASS_CH,
    FLOW_DIR,
    FOLDS_CSV,
    IMG_DIR,
    INST_CH,
    fold_assignments,
    list_pairs,
    split_fold,
    stem_of,
)

NEXT_REPO = ROOT / "external" / "hover_next_train"
PATCH_HW = (256, 256)          # the loader's PanNuke branch hardcodes this size
# get_pannuke always asks for fold1 as train and fold2 as valid (PANNUKE_FOLDS)
TRAIN_SLOT, VALID_SLOT, SPLIT_SLOTS = 1, 2, (1, 2, 3)


def read_pair(img_path, flow_path):
    """One patch -> (RGB uint8 HxWx3, instance int32 HxW, class int32 HxW)."""
    img = tifffile.imread(str(img_path))
    flows = tifffile.imread(str(flow_path))
    if img.ndim != 3 or img.shape[2] != 3:
        raise RuntimeError(f"{img_path}: expected HxWx3 RGB, got {img.shape}")
    if flows.shape[1:] != img.shape[:2] or flows.shape[0] < 2:
        raise RuntimeError(f"{flow_path}: expected (>=2,H,W) matching {img.shape}, "
                           f"got {flows.shape}")
    if tuple(img.shape[:2]) != PATCH_HW:
        raise RuntimeError(f"{img_path}: {img.shape[:2]} != {PATCH_HW}; this loader "
                           f"cannot crop, so the patch must already be 256x256")
    inst = np.rint(flows[INST_CH]).astype(np.int32)
    cls = np.rint(flows[CLASS_CH]).astype(np.int32)
    if cls.max() > 5:
        raise RuntimeError(f"{flow_path}: class id {cls.max()} > 5, out of range")
    return img, inst, cls


def build_split_tree(fold, members, out_root, overwrite):
    """Write one fold's private PanNuke-style tree for a {'train':..,'valid':..}.

    Slot 1 = train, slot 2 = valid, slot 3 = an empty placeholder the loader
    memory-maps but never uses.  Returns {slot: (n_patches, bytes)}.
    """
    rows = {}
    for slot, mode in ((TRAIN_SLOT, "train"), (VALID_SLOT, "valid")):
        rows[slot] = (mode, members[mode])
    rows[SPLIT_SLOTS[-1]] = ("empty", [])

    info = {}
    for slot, (mode, listing) in sorted(rows.items()):
        img_dir = out_root / f"fold{fold}" / "images" / f"fold{slot}"
        msk_dir = out_root / f"fold{fold}" / "masks" / f"fold{slot}"
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)

        names = [
            ("images.npy", img_dir / "images.npy"),
            ("types.npy", img_dir / "types.npy"),
            ("labels.npy", msk_dir / "labels.npy"),
            ("stems.txt", img_dir / "stems.txt"),
        ]
        if mode == "empty":
            # shapes carry the trailing dimension so the loader's np.load works
            _save(np.zeros((0,) + PATCH_HW + (3,), np.uint8), names[0][1], overwrite)
            _save(np.zeros((0,), np.int32), names[1][1], overwrite)
            _save(np.zeros((0,) + PATCH_HW + (2,), np.int32), names[2][1], overwrite)
            (names[3][1]).write_text("")
            info[slot] = {"mode": mode, "n": 0}
            continue

        n = len(listing)
        images = np.zeros((n,) + PATCH_HW + (3,), np.uint8)
        labels = np.zeros((n,) + PATCH_HW + (2,), np.int32)
        for i, (img_path, flow_path) in enumerate(tqdm(listing, desc=f"fold{fold}/{mode}",
                                                       unit="patch", leave=False)):
            img, inst, cls = read_pair(img_path, flow_path)
            images[i] = img
            labels[i, ..., 0] = inst
            labels[i, ..., 1] = cls
        _save(images, names[0][1], overwrite)
        _save(np.zeros(n, np.int32), names[1][1], overwrite)   # types: loaded, unused
        _save(labels, names[2][1], overwrite)
        names[3][1].write_text("".join(f"{stem_of(f)}\n" for _, f in listing))
        info[slot] = {"mode": mode, "n": n,
                      "images_bytes": images.nbytes, "labels_bytes": labels.nbytes}
    return info


def _save(arr, path, overwrite):
    if path.exists() and not overwrite:
        return
    # np.save appends ".npy" to a path that lacks it, so write a file handle
    tmp = path.parent / (path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, arr, allow_pickle=False)
    tmp.replace(path)


def hover_arm_stems(hover_root, fold, mode):
    """Patch names the HoVer-Net arm trains/validates on for this fold."""
    d = Path(hover_root) / f"fold{fold}" / mode
    if not d.is_dir():
        return None
    return sorted(p.stem for p in d.glob("*.npy"))


# ---------------------------------------------------------------- self check
def selfcheck(out_root, folds, args, n_each):
    """Read the stacks back through the vendor loader and diff against the tifs."""
    if str(NEXT_REPO) not in sys.path:
        sys.path.insert(0, str(NEXT_REPO))
    import os

    import torch.distributed as dist
    from src.data_utils import get_pannuke

    # the vendor loader builds a DistributedSampler for its validation split, so
    # it only works under a process group -- `torchrun` gives the real run one,
    # and here we stand up a single-process gloo group to take its place
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29517")
        dist.init_process_group("gloo", rank=0, world_size=1)

    pairs = list_pairs(args.flow_dir, args.img_dir)
    by_stem = {stem_of(f): (i, f) for i, f in pairs}
    fold_of = fold_assignments(pairs, args.folds_csv)
    problems, checked = [], 0

    for fold in folds:
        data_path = str(Path(out_root) / f"fold{fold}")
        params = {
            "data_path": data_path, "fold": 1, "batch_size": args.batch_size,
            # the vendor loader builds a DistributedSampler with drop_last=True
            # over the validation split, so a batch bigger than the split would
            # silently yield zero batches -- keep it at the training size here
            "validation_batch_size": args.batch_size,
            # the vendor DataLoader passes prefetch_factor=2, which torch >=2.0
            # refuses to build with num_workers=0
            "num_workers": 1, "test_as_val": False,
        }
        loaders, val_loader, sz, _, class_names = get_pannuke(params)
        ds = loaders[0].dataset
        print(f"[loader fold{fold}] train {len(ds)} val {len(val_loader.dataset)} "
              f"steps/epoch {sz} classes {class_names}")

        # 1. membership must equal the HoVer-Net arm's, patch for patch
        for slot, mode in ((TRAIN_SLOT, "train"), (VALID_SLOT, "valid")):
            stem_file = Path(out_root) / f"fold{fold}" / "images" / f"fold{slot}" / "stems.txt"
            written = [s for s in stem_file.read_text().split("\n") if s]
            want, valid = split_fold(pairs, fold_of, fold, args.seed, args.val_frac)
            listing = want if mode == "train" else valid
            if args.limit:          # a partial tree cannot be compared to the arms
                listing = listing[:args.limit]
            expect = [stem_of(f) for _, f in listing]
            if written != expect:
                problems.append(f"fold{fold}/{mode}: rows differ from "
                                f"convert_nucseg_to_hover's split "
                                f"({len(set(written) ^ set(expect))} by name, "
                                f"{sum(a != b for a, b in zip(written, expect))} by row)")
            other = None if args.limit else hover_arm_stems(Path(args.hover_root), fold, mode)
            if other is not None and other != sorted(written):
                problems.append(f"fold{fold}/{mode}: differs from the HoVer-Net arm "
                                f"({len(set(other) ^ set(written))} patches in "
                                f"symmetric difference)")

        # 2. compare rows back against the tif files by name, then prove one
        #    batch survives the sampler + collate the training loop uses
        for row in range(min(n_each, len(ds))):
            raw, gt = ds[row]
            stem = _stem_at(out_root, fold, TRAIN_SLOT, row)
            if stem is None:
                continue
            img_path, flow_path = by_stem[stem]
            img, inst, cls = read_pair(img_path, flow_path)
            if tuple(raw.shape[:2]) != PATCH_HW:
                problems.append(f"fold{fold}: dataset row {row} is {raw.shape}")
                continue
            if raw.min() < -1e-6 or raw.max() > 1.0 + 1e-6:
                problems.append(f"{stem}: image not scaled to [0,1] "
                                f"({raw.min():.3f},{raw.max():.3f})")
            if not np.array_equal(np.rint(raw * 255).astype(np.uint8), img):
                problems.append(f"{stem}: image pixels changed by the round trip")
            if not np.array_equal(gt[..., 0].astype(np.int32), inst):
                problems.append(f"{stem}: instance channel != typed flow")
            if not np.array_equal(gt[..., 1].astype(np.int32), cls):
                problems.append(f"{stem}: class channel != typed flow")
            # the loader's own third channel: 0 bg, 1 interior, 2 border
            three = gt[..., 2].astype(np.int32)
            if set(np.unique(three)) - {0, 1, 2}:
                problems.append(f"{stem}: 3-channel map holds {np.unique(three)}")
            if not np.array_equal(three > 0, inst > 0):
                problems.append(f"{stem}: 3-channel foreground != inst>0")
            if inst.max() > 0 and (three == 2).sum() == 0:
                problems.append(f"{stem}: nuclei present but no border pixels")
            checked += 1

        raw_b, gt_b = next(iter(loaders[0]))
        # the Dataset yields (H, W, C) rows; the training step permutes to CHW
        if tuple(raw_b.shape[1:3]) != PATCH_HW or raw_b.shape[3] != 3 \
                or gt_b.shape[3] != 3:
            problems.append(f"fold{fold}: batch came out {tuple(raw_b.shape)} / "
                            f"{tuple(gt_b.shape)}")
    print(f"[selfcheck] {checked} patches round-tripped through the vendor loader")
    if checked < 3:
        print("[selfcheck] FAIL: too few patches checked to say anything")
        return 1
    if problems:
        print("[selfcheck] FAIL")
        for p in problems[:20]:
            print("   ", p)
        return 1
    print("[selfcheck] OK: same patches as the HoVer-Net arm, pixels/labels survive "
          "the stacked format and the loader's 3-channel target")
    return 0


def _stem_at(out_root, fold, slot, row):
    """The patch name stored at a given row of one stacked array."""
    f = Path(out_root) / f"fold{fold}" / "images" / f"fold{slot}" / "stems.txt"
    names = f.read_text().split("\n")
    return names[row] if row < len(names) and names[row] else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flow-dir", default=str(FLOW_DIR))
    ap.add_argument("--img-dir", default=str(IMG_DIR))
    ap.add_argument("--folds-csv", default=str(FOLDS_CSV))
    ap.add_argument("--out", default=str(ROOT / "data" / "next_nucseg"))
    ap.add_argument("--hover-root", default=str(ROOT / "data" / "hover_nucseg"),
                    help="the HoVer-Net arm's fold directories, for the cross-check")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--batch-size", type=int, default=4, help="selfcheck only")
    ap.add_argument("--limit", type=int, default=0, help="selfcheck: cap patches/fold")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--selfcheck", type=int, default=0,
                    help="check this many batches per fold through the vendor loader")
    args = ap.parse_args()

    pairs = list_pairs(args.flow_dir, args.img_dir)
    if not pairs:
        raise SystemExit(f"no typed flows in {args.flow_dir}")
    fold_of = fold_assignments(pairs, args.folds_csv)
    per_fold = {}
    for k, v in fold_of.items():
        per_fold[v] = per_fold.get(v, 0) + 1
    print(f"[data] {len(pairs)} patches, holdout sizes {dict(sorted(per_fold.items()))}")

    want = [int(x) for x in args.folds.split(",") if x != ""]
    manifest = {}
    for fold in want:
        train, valid = split_fold(pairs, fold_of, fold, args.seed, args.val_frac)
        if args.limit:
            train, valid = train[:args.limit], valid[:args.limit]
        info = build_split_tree(fold, {"train": train, "valid": valid},
                                Path(args.out), args.overwrite)
        manifest[f"fold{fold}"] = {
            "train": info[TRAIN_SLOT]["n"], "valid": info[VALID_SLOT]["n"],
            "holdout": per_fold.get(fold, 0),
            "steps_per_epoch": int(info[TRAIN_SLOT]["n"] / args.batch_size),
        }
        print(f"[fold {fold}] {manifest[f'fold{fold}']['train']} train / "
              f"{manifest[f'fold{fold}']['valid']} valid -> {Path(args.out) / f'fold{fold}'}")
    with open(Path(args.out) / "manifest.json", "w") as f:
        json.dump({"seed": args.seed, "val_frac": args.val_frac,
                   "patch_hw": list(PATCH_HW), "nr_patches": len(pairs),
                   "slots": {"train": TRAIN_SLOT, "valid": VALID_SLOT,
                             "unused": SPLIT_SLOTS[-1]},
                   "folds": manifest}, f, indent=2)
    print(f"[done] manifest -> {Path(args.out) / 'manifest.json'}")

    if args.selfcheck:
        return selfcheck(Path(args.out), want, args, args.selfcheck)
    return 0


if __name__ == "__main__":
    sys.exit(main())
