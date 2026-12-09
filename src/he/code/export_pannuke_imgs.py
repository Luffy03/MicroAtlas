"""Export PanNuke patches to PNG so the HoVer-NeXt CLI can read them.

The inference repo takes a text manifest of image files and only accepts common
image formats, so the training tiffe have to be written out. The recipe is pinned
by construction: `imread(tif)[..., :3]` written as a lossless RGB PNG reproduces
all 158 files already in data/benchmark_val_imgs byte-for-bit (verified), so a
full-fold export here is the same distribution the 158-patch scores were produced
from -- nothing about the input changes except how many patches there are.

The patch list comes from train_pannuke_typed.list_pairs(), i.e. the same source of
truth eval_benchmark_val.py scores against, so the manifest and the scored set can
never drift apart. (Raw IMG_DIR globbing is not enough: every patch ships three
tifs -- image, _mask and _mask_flows -- so a `*_fold3_*.tif` glob gives 3x the count.)

Usage:
  python src/he/code/export_pannuke_imgs.py --fold 3
"""

import argparse
import sys
import time
from pathlib import Path

import imageio.v3 as iio
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_pannuke_typed import list_pairs

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--out-dir", default=None,
                    help="default: data/pannuke_fold{fold}_imgs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "data" / f"pannuke_fold{args.fold}_imgs"
    out_dir.mkdir(parents=True, exist_ok=True)
    srcs = [Path(img) for img, _ in list_pairs() if f"_fold{args.fold}_" in Path(img).name]
    if not srcs:
        raise SystemExit(f"no fold{args.fold} patches in list_pairs()")

    manifest = out_dir.parent / f"pannuke_fold{args.fold}_imgs.txt"
    t0, written = time.time(), 0
    for k, src in enumerate(srcs):
        dst = out_dir / f"{src.stem}.png"
        if not dst.exists():
            iio.imwrite(dst, tifffile.imread(src)[..., :3])
            written += 1
        if (k + 1) % 500 == 0:
            print(f"  {k+1}/{len(srcs)}  {time.time()-t0:.0f}s", flush=True)
    manifest.write_text("".join(f"{out_dir / f'{s.stem}.png'}\n" for s in srcs))
    print(f">>> {len(srcs)} patches ({written} newly written) in {time.time()-t0:.0f}s")
    print(f">>> images  {out_dir}")
    print(f">>> manifest {manifest}")


if __name__ == "__main__":
    main()
