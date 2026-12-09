"""Attach the PanNuke nucleus class map to the precomputed cellpose flow files.

cellpose training expects one label array per image laid out as

    [instance labels, class map, cellprob, flowY, flowX]

`train._get_batch` drops channel 0 (instance labels) and `train._loss_fn_class`
then reads the remaining channel 0 as the per-pixel class target for the extra
cross-entropy head. `dynamics.labels_to_flows` produces channels
[instance labels, cellprob, flowY, flowX] and recognises a >1-channel input as
"flows precomputed", so the class map only has to be inserted as channel 1 --
no flows need to be recomputed here.

The class maps come from prepare_typed_labels.py
(src/he/data/pan_typed/fold<k>_classmaps.npy, row order == PanNuke_fold<k>_<row+1>.tif).

Output: src/he/data/pan_typed/flows/PanNuke_fold<k>_<i>_flows_typed.tif, plus
summary.json with per-class pixel / nucleus counts and a consistency check
between the class map and the instance labels.

Usage:
    python src/he/code/prepare_pannuke_typed_flows.py [--folds 1 2 3] [--overwrite]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from tqdm import tqdm

CLASS_NAMES = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]
ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data" / "raw" / "pannuke_tifs" / "train"
CLASSMAP_DIR = ROOT / "data" / "pan_typed"


def majority_class(inst, cls):
    """Most frequent class id inside every instance (0 where the instance is empty)."""
    n = int(inst.max())
    out = np.zeros(n + 1, dtype=np.uint8)
    for j in range(1, n + 1):
        vals = cls[inst == j]
        if vals.size:
            out[j] = np.bincount(vals, minlength=len(CLASS_NAMES) + 1).argmax()
    return out


def build_fold(fold, out_dir, overwrite=False):
    cmap_path = CLASSMAP_DIR / f"fold{fold}_classmaps.npy"
    if not cmap_path.exists():
        return {"status": "missing", "classmaps": str(cmap_path)}
    classmaps = np.load(cmap_path, mmap_mode="r")

    n = classmaps.shape[0]
    px_counts = np.zeros(len(CLASS_NAMES) + 1, dtype=np.int64)
    nuc_counts = np.zeros(len(CLASS_NAMES) + 1, dtype=np.int64)
    bad_px = missing_px = 0
    written = skipped = missing = 0

    for row in tqdm(range(n), desc=f"fold{fold}", unit="img"):
        i = row + 1
        stem = f"PanNuke_fold{fold}_{i}"
        src = IMG_DIR / f"{stem}_mask_flows.tif"
        dst = out_dir / f"{stem}_flows_typed.tif"
        if not src.exists():
            missing += 1
            continue
        if dst.exists() and not overwrite:
            skipped += 1
            continue

        flows = tifffile.imread(src)  # (4, 256, 256) float32: inst, cellprob, flowY, flowX
        if flows.ndim != 3 or flows.shape[0] != 4:
            raise ValueError(f"{src}: expected 4 channels, got {flows.shape}")
        inst = flows[0].astype(np.uint16)
        cls = np.asarray(classmaps[row])

        # class map and instance labels are both derived from the official masks,
        # so class pixels should sit exactly on nuclei
        bad_px += int(((cls > 0) & (inst == 0)).sum())
        missing_px += int(((cls == 0) & (inst > 0)).sum())

        lbls = np.concatenate((inst[np.newaxis].astype(np.float32),
                               cls[np.newaxis].astype(np.float32), flows[1:]), axis=0)
        tifffile.imwrite(dst, lbls, compression="zlib")

        px_counts += np.bincount(cls.ravel(), minlength=len(CLASS_NAMES) + 1)
        # index 0 holds the empty id of each image, so skip it when counting nuclei
        nuc = majority_class(inst, cls)
        nuc_counts += np.bincount(nuc[1:], minlength=len(CLASS_NAMES) + 1)
        written += 1

    total_px = int(px_counts.sum())
    return {
        "n_images": int(n),
        "written": written,
        "skipped_existing": skipped,
        "missing_flow_files": missing,
        "pixel_counts": dict(zip(["background"] + CLASS_NAMES, px_counts.tolist())),
        "nucleus_counts": dict(zip(["nuclei_without_class"] + CLASS_NAMES, nuc_counts.tolist())),
        "classmap_off_nucleus_px": bad_px,
        "classmap_off_nucleus_frac": float(bad_px / max(total_px, 1)),
        "nucleus_px_without_class": missing_px,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(CLASSMAP_DIR / "flows"))
    ap.add_argument("--folds", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary = (json.loads(summary_path.read_text())
               if summary_path.exists() and not args.overwrite else {})
    for fold in args.folds:
        summary[f"fold{fold}"] = build_fold(fold, out_dir, overwrite=args.overwrite)
        print(f"fold{fold}", json.dumps(summary[f"fold{fold}"]), flush=True)
    summary_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
