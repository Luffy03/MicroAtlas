"""Build per-pixel nucleus class maps from the official PanNuke masks.npy channels.

Official layout (see fold README): masks.npy is (N, 256, 256, 6) with channels
0 Neoplastic, 1 Inflammatory, 2 Connective/Soft tissue, 3 Dead, 4 Epithelial,
5 Background. Channel 5 is a binary background mask, so the per-nucleus class
has to be recovered from channels 0-4. The fold-level `types.npy` only stores
the tissue name of each patch, not the cell class.

Row order matches the official fold order, which is the same order as
data/raw/pannuke_tifs/train/PanNuke_fold<k>_<i>.tif with i = row + 1
(verified on 210 randomly drawn patches, 0 pixel mismatches).

Output: src/he/data/pan_typed/<fold>_classmaps.npy, uint8 (N, 256, 256),
0 = no nucleus, 1..5 = class id + 1.
"""

import argparse
import json
from pathlib import Path

import numpy as np

CLASS_NAMES = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "pannuke_official"

FOLDS = {
    "fold1": RAW / "fold_1" / "masks" / "fold1" / "masks.npy",
    "fold2": RAW / "fold_2_tmp" / "Fold 2" / "masks" / "fold2" / "masks.npy",
    "fold3": RAW / "fold_3_tmp" / "Fold 3" / "masks" / "fold3" / "masks.npy",
}


def build(mask_path: Path, out_path: Path, chunk: int = 64):
    masks = np.load(mask_path, mmap_mode="r")
    n = masks.shape[0]
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8,
                                    shape=(n, masks.shape[1], masks.shape[2]))
    counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    empty = 0
    for start in range(0, n, chunk):
        block = np.asarray(masks[start:start + chunk])
        cls = np.zeros(block.shape[:3], dtype=np.uint8)
        # Later classes win on overlap; overlaps are rare and a few px at most.
        for c in range(len(CLASS_NAMES)):
            cls[block[..., c] > 0] = c + 1
        out[start:start + chunk] = cls
        for c in range(len(CLASS_NAMES)):
            counts[c] += int((cls == c + 1).sum())
        empty += int((cls.sum(axis=(1, 2)) == 0).sum())
        del block, cls
    out.flush()
    return {"n_images": int(n), "empty_images": empty,
            "class_pixel_counts": dict(zip(CLASS_NAMES, counts.tolist()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "pan_typed"))
    ap.add_argument("--folds", nargs="*", default=list(FOLDS))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for fold in args.folds:
        path = FOLDS[fold]
        if not path.exists():
            summary[fold] = {"status": "missing", "path": str(path)}
            continue
        dest = out_dir / f"{fold}_classmaps.npy"
        summary[fold] = build(path, dest)
        summary[fold]["out"] = str(dest)
        print(fold, summary[fold], flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
