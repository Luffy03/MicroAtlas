"""Convert the NucSeg typed patches into the .npy layout HoVer-Net trains on,
and lay out the same five-fold split our own arm used.

HoVer-Net's `FileLoader` reads one .npy per patch and slices it as
    img = data[..., :3]   -> uint8 RGB
    ann = data[..., 3:]   -> int32, channel 0 = instance map, channel 1 = type map
(hover/regression targets are generated on the fly by `gen_targets`, so they
are not stored).  `extract_patches.py` writes the whole array in one dtype, so
RGB ends up living inside an int32 array -- we do the same.

Our typed flows are `<stem>_flows_typed.tif` with channels
    [instance labels, class map (0=background, 1..5 cell types), foreground, flowY, flowX]
so the conversion is a channel pick plus a transpose.  The class ids already
run 0..5 with 0 = background, which is exactly what `nr_types=6` expects -- no
remapping.

The train/valid split per fold is rebuilt with the *same rule* as
train_pannuke_typed.py (drop the holdout fold, then RandomState(seed) over the
remaining pairs sorted by name, round(val_frac) of them become validation), so
the HoVer-Net arm sees the same patches as ours.  Those sets are materialised
as symlink directories because `run_train.py` only globs `<dir>/*.npy`.

Usage:
  # convert everything + build all five fold directories
  python src/he/code/convert_nucseg_to_hover.py --jobs 16

  # just check the conversion against the official loader
  ... --selfcheck 8
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import tifffile
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
FLOW_DIR = ROOT / "data" / "nucseg_typed" / "flows"
IMG_DIR = ROOT / "data" / "raw" / "nucseg_tifs" / "train"
FOLDS_CSV = ROOT / "data" / "nucseg_typed" / "cv5_folds.csv"
HOVER_REPO = ROOT / "external" / "hover_net"

INST_CH, CLASS_CH = 0, 1


def stem_of(flow_path):
    return Path(flow_path).name.replace("_flows_typed.tif", "")


def list_pairs(flow_dir, img_dir):
    """(image, typed flow) pairs sorted by patch name -- same order as ours."""
    pairs = []
    for flow_path in sorted(Path(flow_dir).glob("*_flows_typed.tif")):
        img_path = Path(img_dir) / f"{stem_of(flow_path)}.tif"
        if img_path.exists():
            pairs.append((img_path, flow_path))
    return pairs


def fold_assignments(pairs, folds_csv):
    fold_of = {}
    with open(folds_csv) as f:
        for row in csv.DictReader(f):
            fold_of[row["stem"]] = int(row["fold"])
    unknown = [p for p in pairs if stem_of(p[1]) not in fold_of]
    if unknown:
        raise SystemExit(f"{len(unknown)} patches missing from {folds_csv}")
    return fold_of


def split_fold(pairs, fold_of, fold, seed, val_frac):
    """Train/valid patch lists for one fold, following train_pannuke_typed.py."""
    pool = [p for p in pairs if fold_of[stem_of(p[1])] != fold]
    perm = np.random.RandomState(seed).permutation(len(pool))
    n_val = int(round(val_frac * len(perm)))
    valid = [pool[i] for i in np.sort(perm[:n_val])]
    train = [pool[i] for i in np.sort(perm[n_val:])]
    return train, valid


def convert_one(img_path, flow_path, dst):
    img = tifffile.imread(str(img_path))
    flows = tifffile.imread(str(flow_path))
    if img.ndim != 3 or img.shape[2] != 3:
        raise RuntimeError(f"{img_path}: expected HxWx3 RGB, got {img.shape}")
    if flows.shape[1:] != img.shape[:2] or flows.shape[0] < 2:
        raise RuntimeError(f"{flow_path}: expected (>=2,H,W) matching {img.shape}, "
                           f"got {flows.shape}")
    inst = np.rint(flows[INST_CH]).astype(np.int32)
    cls = np.rint(flows[CLASS_CH]).astype(np.int32)
    patch = np.concatenate([img.astype(np.int32), inst[..., None], cls[..., None]],
                           axis=-1)
    tmp = dst.parent / (dst.name + ".tmp")
    with open(tmp, "wb") as fh:            # np.save would append ".npy" to a path
        np.save(fh, patch)
    os.replace(tmp, dst)
    return patch.shape, int(inst.max()), int(cls.max())


def do_convert(pairs, patch_dir, jobs, overwrite):
    patch_dir.mkdir(parents=True, exist_ok=True)
    todo, done = [], 0
    for img_path, flow_path in pairs:
        dst = patch_dir / f"{stem_of(flow_path)}.npy"
        if dst.exists() and not overwrite:
            done += 1
            continue
        todo.append((img_path, flow_path, dst))
    print(f"[convert] {done} already present, {len(todo)} to write -> {patch_dir}")

    if jobs > 1 and todo:
        import multiprocessing as mp
        with mp.Pool(jobs) as pool:
            results = list(tqdm(pool.imap_unordered(_convert_worker, todo, chunksize=8),
                                total=len(todo), desc="npy", unit="patch"))
    else:
        results = [_convert_worker(item) for item in tqdm(todo, desc="npy", unit="patch")]
    errors = [r for r in results if isinstance(r, tuple) and r[0] == "ERROR"]
    if errors:
        for kind, path, msg in errors[:20]:
            print(f"[convert] FAILED {path}: {msg}")
        raise SystemExit(f"[convert] {len(errors)} patches failed to convert")
    return patch_dir


def _convert_worker(item):
    img_path, flow_path, dst = item
    try:
        return convert_one(img_path, flow_path, dst)
    except Exception as exc:            # keep the pool alive, report at the end
        return ("ERROR", str(img_path), str(exc))


def link_fold_dir(listing, fold_dir, patches_dir):
    """(Re)create fold_dir/train and fold_dir/valid as symlink directories."""
    for mode, members in (("train", listing["train"]), ("valid", listing["valid"])):
        target = Path(fold_dir) / mode
        if target.is_symlink() or target.exists():
            if target.is_dir() and not target.is_symlink():
                for p in target.glob("*.npy"):
                    p.unlink()
            else:
                raise SystemExit(f"{target} exists and is not a directory")
        else:
            target.mkdir(parents=True)
        for _, flow_path in members:
            src = Path(patches_dir) / f"{stem_of(flow_path)}.npy"
            if not src.exists():
                raise SystemExit(f"{src} missing -- run the conversion first")
            link = target / src.name
            if not link.exists():
                link.symlink_to(src)
    return len(listing["train"]), len(listing["valid"])


# ---------------------------------------------------------------- self check
def selfcheck(pairs, fold_of, args, n_each):
    """Feed converted patches through the OFFICIAL loader and compare."""
    sys.path.insert(0, str(HOVER_REPO))
    from dataloader.train_loader import FileLoader
    from misc.utils import cropping_center

    act, out = args.act_shape, args.out_shape
    problems = []
    checked = empty = nonempty = 0
    for fold in sorted(set(fold_of.values())):
        train, valid = split_fold(pairs, fold_of, fold, args.seed, args.val_frac)
        for img_path, flow_path in valid[:n_each]:
            stem = stem_of(flow_path)
            path = Path(args.patches) / f"{stem}.npy"
            if not path.exists():
                problems.append(f"{path} missing")
                continue
            raw = tifffile.imread(str(flow_path))
            gt_inst = np.rint(raw[INST_CH]).astype(np.int32)
            gt_cls = np.rint(raw[CLASS_CH]).astype(np.int32)

            loader = FileLoader([str(path)], mode="valid", with_type=True,
                                input_shape=act, mask_shape=out,
                                setup_augmentor=True,
                                target_gen=(_hover_gen(), {}))
            feed = loader[0]

            inst_crop = cropping_center(gt_inst, out)
            cls_crop = cropping_center(gt_cls, out)
            np_pred = np.array(feed["np_map"])
            tp_pred = np.array(feed["tp_map"])
            hv_pred = np.array(feed["hv_map"])
            img_pred = np.array(feed["img"])

            if np_pred.shape != inst_crop.shape:
                problems.append(f"{stem}: np_map {np_pred.shape} vs {inst_crop.shape}")
                continue
            if not np.array_equal(np_pred.astype(bool), inst_crop.astype(bool)):
                d = int((np_pred.astype(bool) ^ inst_crop.astype(bool)).sum())
                problems.append(f"{stem}: np_map disagrees with inst>0 on {d} px")
            if not np.array_equal(tp_pred, cls_crop):
                d = int((tp_pred != cls_crop).sum())
                problems.append(f"{stem}: tp_map disagrees with class map on {d} px")
            # hv must be +/-1-ish inside nuclei and carry real gradient
            inside = inst_crop.astype(bool)
            if inside.sum() == 0:
                # the centre 164x164 of a 256x256 patch can genuinely be empty;
                # nothing to compare gradients against, so just count it
                empty += 1
            else:
                nonempty += 1
                hv_in = hv_pred[inside]
                if not (-1.001 <= hv_in.min() and hv_in.max() <= 1.001):
                    problems.append(f"{stem}: hv outside [-1,1] "
                                    f"({hv_in.min():.3f},{hv_in.max():.3f})")
                if np.abs(hv_in).mean() < 1e-3:
                    problems.append(f"{stem}: hv is degenerate")
            # the loader hands back the 256 crop of the stored RGB
            gt_img = cropping_center(tifffile.imread(str(img_path)), act)
            if img_pred.shape != gt_img.shape:
                problems.append(f"{stem}: img {img_pred.shape} vs {gt_img.shape}")
            elif not np.array_equal(img_pred, gt_img):
                problems.append(f"{stem}: img pixels changed")
            checked += 1
        if checked >= 60:
            break

    print(f"[selfcheck] {checked} converted patches run through the official "
          f"FileLoader ({act} -> {out}): {nonempty} with nuclei in the crop, "
          f"{empty} empty")
    if nonempty < 5:
        print("[selfcheck] FAIL: too few non-empty crops to judge the hv targets")
        return 1
    if problems:
        print("[selfcheck] FAIL")
        for p in problems[:20]:
            print("   ", p)
        return 1
    print("[selfcheck] OK: np/tp/hv/img all consistent with the typed flows")
    return 0


def _hover_gen():
    sys.path.insert(0, str(HOVER_REPO))
    from models.hovernet.targets import gen_targets
    return gen_targets


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flow-dir", default=str(FLOW_DIR))
    ap.add_argument("--img-dir", default=str(IMG_DIR))
    ap.add_argument("--folds-csv", default=str(FOLDS_CSV))
    ap.add_argument("--out", default=str(ROOT / "data" / "hover_nucseg"))
    ap.add_argument("--patches", default="", help="npy directory (default <out>/patches)")
    ap.add_argument("--folds", default="0,1,2,3,4", help="which fold dirs to build")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--act-shape", type=int, nargs=2, default=[256, 256],
                    help="network input patch, `fast` mode wants 256")
    ap.add_argument("--out-shape", type=int, nargs=2, default=[164, 164],
                    help="network output patch, `fast` mode wants 164")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--selfcheck", type=int, default=0,
                    help="run N valid patches per fold through the official loader")
    ap.add_argument("--skip-convert", action="store_true")
    args = ap.parse_args()

    args.patches = args.patches or str(Path(args.out) / "patches")
    pairs = list_pairs(args.flow_dir, args.img_dir)
    if not pairs:
        raise SystemExit(f"no typed flows in {args.flow_dir}")
    fold_of = fold_assignments(pairs, args.folds_csv)
    per_fold = {}
    for k, v in fold_of.items():
        per_fold[v] = per_fold.get(v, 0) + 1
    print(f"[data] {len(pairs)} patches, holdout sizes {dict(sorted(per_fold.items()))}")

    if not args.skip_convert:
        do_convert(pairs, Path(args.patches), args.jobs, args.overwrite)
    if args.selfcheck:
        rc = selfcheck(pairs, fold_of, args, args.selfcheck)
        if rc:
            return rc

    want = [int(x) for x in args.folds.split(",") if x != ""]
    manifest = {}
    for fold in want:
        train, valid = split_fold(pairs, fold_of, fold, args.seed, args.val_frac)
        fold_dir = Path(args.out) / f"fold{fold}"
        n_tr, n_va = link_fold_dir({"train": train, "valid": valid}, fold_dir,
                                   args.patches)
        manifest[f"fold{fold}"] = {"train": n_tr, "valid": n_va,
                                   "holdout": per_fold.get(fold, 0)}
        print(f"[fold {fold}] {n_tr} train / {n_va} valid  -> {fold_dir}")
    with open(Path(args.out) / "manifest.json", "w") as f:
        json.dump({"seed": args.seed, "val_frac": args.val_frac,
                   "act_shape": args.act_shape, "out_shape": args.out_shape,
                   "nr_patches": len(pairs), "folds": manifest}, f, indent=2)
    print(f"[done] manifest -> {Path(args.out) / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
