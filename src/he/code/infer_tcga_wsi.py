"""Whole-slide nuclei segmentation + 5-class typing for the TCGA H&E cohort.

Runs the PanNuke-typed microatlas weights (src/he/data/pannuke_he/models/
microatlas_he_pannuke5) over one slide: Otsu tissue mask, 1024 core + 128 px
context tiles, per-tile cellpose inference, then a nucleus table plus two
preview renders (whole-slide class map, one zoomed tile).

Working scale is 0.5 um/px by default. cellpose rescales each tile by
diam_mean / diameter, so asking for a 0.5 um/px nucleus (~12.8 px) costs the
same as any other working scale -- the model always sees ~30 px nuclei. What
changes is field of view per tile, not compute.

Usage:
  python src/he/code/infer_tcga_wsi.py \
      --slide <path.svs> --out-dir HE/result/tcga_preview --gpu 0 [--max-tiles 3]
"""

import argparse
import contextlib
import csv
import io
import json
import math
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import openslide
import torch
from skimage.measure import regionprops

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data" / "pannuke_he" / "models" / "microatlas_he_pannuke5"

CORE = 1024           # usable tile edge at the working scale
CTX = 128             # context ring, so nuclei on tile borders are not cut
# NOTE: CORE=2048 was measured and is slower (24.2 s/tile for 4x the area beats
# 4x4.4 s of 1024 tiles only if the per-tile cost stayed flat, and it does not:
# cellpose globals, resizes and dynamics all scale with the whole tile image).
MIN_TISSUE = 0.05     # keep tiles with >= 5% tissue
TARGET_MPP = 0.5      # working scale (um/px)
NUC_UM = 6.4          # measured PanNuke nucleus diameter (result/pannuke_nuc_size.txt)

CLASS_NAMES = {1: "Neoplastic", 2: "Inflammatory", 3: "Connective",
               4: "Dead", 5: "Epithelial"}
CLASS_RGB = np.array([
    [0, 0, 0],         # 0 background
    [230, 40, 40],     # neoplastic   red
    [40, 190, 80],     # inflammatory green
    [40, 90, 230],     # connective   blue
    [240, 220, 40],    # dead         yellow
    [250, 150, 40],    # epithelial   orange
], dtype=np.uint8)


def load_model(device):
    """Same 9-channel construction the training script used, then load weights."""
    from cellpose import models

    from train_pannuke_typed import build_class_net, resolve_pretrained

    pretrained = resolve_pretrained("microatlas")
    net = build_class_net(pretrained, device)
    state = torch.load(WEIGHTS, map_location=device)
    net.load_state_dict(state, strict=False)
    net.eval()
    model = models.CellposeModel(device=device, pretrained_model=pretrained)
    model.net = net
    return model, pretrained


def tissue_grid(slide, ds):
    """Otsu tissue mask on a thumbnail, aggregated to the tile grid."""
    w_t = int(round(slide.dimensions[0] / ds))
    h_t = int(round(slide.dimensions[1] / ds))
    nx, ny = math.ceil(w_t / CORE), math.ceil(h_t / CORE)

    scale = max(1.0, max(w_t, h_t) / 2048)          # keep the thumbnail small
    thumb = slide.get_thumbnail((int(w_t / scale), int(h_t / scale)))
    arr = np.asarray(thumb.convert("RGB"))
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    sat = cv2.medianBlur(hsv[:, :, 1], 7)
    _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

    block = cv2.resize(mask, (nx, ny), interpolation=cv2.INTER_AREA) / 255.0
    return block >= MIN_TISSUE, block, arr, (w_t, h_t), (nx, ny)


def read_tile(slide, x_t, y_t, ds, out):
    """Read a (CORE+2*CTX) square around tile (x_t, y_t) at the working scale."""
    lvl = slide.get_best_level_for_downsample(ds)
    ld = slide.level_downsamples[lvl]
    read_px = max(1, int(round(out * ds / ld)))
    x0 = int(round((x_t - CTX) * ds))
    y0 = int(round((y_t - CTX) * ds))
    region = slide.read_region((x0, y0), lvl, (read_px, read_px)).convert("RGB")
    arr = np.asarray(region)
    if arr.shape[0] != out or arr.shape[1] != out:
        arr = cv2.resize(arr, (out, out), interpolation=cv2.INTER_AREA)
    return arr


def infer_tile(model, tile, diameter, batch_size=8, bsize=256, dtype="fp32"):
    """Return (instance mask, class map) cropped to the tile's own size.

    cellpose rescales by diam_mean/diameter, so both the mask and the class
    logits come back larger than the tile (and not at the same size as each
    other); resize the labels and crop the padding off the bottom-right.

    dtype="bf16" runs the forward pass under autocast; cellpose still does the
    dynamics on CPU in fp32, so only the convolutions change precision.
    """
    from fastremap import renumber

    ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if dtype == "bf16"
           else contextlib.nullcontext())
    with ctx:
        masks, _, styles = model.eval(
            [tile], diameter=diameter, bsize=bsize, batch_size=batch_size,
            flow_threshold=0.4, cellprob_threshold=0.0,
        )
    inst = np.asarray(masks[0]).astype(np.int32).squeeze()
    logits = np.asarray(styles).squeeze()
    if inst.size == 0 or logits.ndim != 3:
        return None, None
    cls = logits.argmax(axis=-1).astype(np.uint8)   # cellpose returns (H, W, C)
    if cls.shape != inst.shape:
        cls = cv2.resize(cls, (inst.shape[1], inst.shape[0]),
                         interpolation=cv2.INTER_NEAREST)
    h, w = tile.shape[:2]
    inst, cls = inst[:h, :w], cls[:h, :w].astype(np.int32)
    inst[cls == 0] = 0
    inst = renumber(inst)[0].astype(np.int32)
    return inst, cls


def tile_nuclei(inst, cls, x_t, y_t, ds, out):
    """Nucleus rows whose centroid sits in the core (context ring is discarded)."""
    rows = []
    lo, hi = CTX, out - CTX
    for prop in regionprops(inst):
        cy, cx = prop.centroid
        if not (lo <= cy < hi and lo <= cx < hi):
            continue
        label = prop.label
        vals, counts = np.unique(cls[inst == label], return_counts=True)
        if vals.size == 0:
            continue
        k = int(vals[counts.argmax()])
        if k == 0:
            continue
        rows.append((
            (x_t - CTX + cx) * ds,      # full-resolution slide pixels
            (y_t - CTX + cy) * ds,
            k, prop.area * ds * ds,     # um^2
        ))
    return rows


def tile_stats(inst, cls):
    """Vectorised per-label centroid, pixel area and majority class.

    regionprops walks the label image in a Python loop (~2 s per tile); three
    bincounts over the flat array do the same job in milliseconds. Returned
    arrays are indexed by label, so index 0 is unused.
    """
    nmax = int(inst.max())
    if nmax == 0:
        return None
    flat = inst.ravel()
    idx = np.flatnonzero(flat)
    if idx.size == 0:
        return None
    _, w = inst.shape
    labs = flat[idx]
    ys, xs = np.divmod(idx, w)
    cnt = np.bincount(labs, minlength=nmax + 1).astype(np.float64)
    cy = np.bincount(labs, weights=ys, minlength=nmax + 1) / np.maximum(cnt, 1)
    cx = np.bincount(labs, weights=xs, minlength=nmax + 1) / np.maximum(cnt, 1)
    comb = labs.astype(np.int64) * 8 + cls.ravel()[idx].astype(np.int64)
    hist = np.bincount(comb, minlength=(nmax + 1) * 8).reshape(nmax + 1, 8)
    return cy, cx, cnt, hist.argmax(axis=1)


def process_tile(inst, cls, x_t, y_t, ds, out, want_mask):
    """CPU side of one tile: nucleus rows plus a pre-compressed mask entry.

    Runs on a worker thread while the next tile sits on the GPU. The zip is
    opened with ZIP_STORED, so the deflate happens here instead of blocking
    the main loop.
    """
    stats = tile_stats(inst, cls)
    if stats is None:
        return [], None, None
    cy, cx, area, kind = stats
    lo, hi = CTX, out - CTX
    keep = (cy >= lo) & (cy < hi) & (cx >= lo) & (cx < hi) & (kind > 0)
    keep[0] = False
    kept = np.flatnonzero(keep)
    rows = [((x_t - CTX + cx[l]) * ds, (y_t - CTX + cy[l]) * ds,
             int(kind[l]), area[l] * ds * ds) for l in kept]
    if not (want_mask and kept.size):
        return rows, None, None
    lut = np.zeros(int(inst.max()) + 1, dtype=np.uint16)
    lut[kept] = np.arange(1, kept.size + 1, dtype=np.uint16)
    meta = json.dumps(dict(x=int(x_t), y=int(y_t), ds=float(ds), n=int(kept.size),
                           h=int(inst.shape[0]), w=int(inst.shape[1])))
    buf = io.BytesIO()
    np.savez(buf, inst=lut[inst], kinds=kind[kept].astype(np.uint8), meta=meta)
    return rows, zlib.compress(buf.getvalue(), 6), f"tile_x{x_t:06d}_y{y_t:06d}.npz"


def render_overview(thumb, nuclei, out_path, title, slide_w, slide_h):
    """Whole-slide class map: one dot per nucleus on top of the thumbnail."""
    h, w = thumb.shape[:2]
    canvas = (thumb.astype(np.float32) * 0.85 + 255 * 0.15).astype(np.uint8)
    if nuclei:
        arr = np.array(nuclei, dtype=np.float64)
        px = np.clip((arr[:, 0] * w / slide_w).astype(int), 0, w - 1)
        py = np.clip((arr[:, 1] * h / slide_h).astype(int), 0, h - 1)
        # one pixel per nucleus: dots must stay smaller than the gaps between
        # glands, otherwise the tissue underneath disappears entirely
        r = 1
        for cid in range(1, 6):
            sel = arr[:, 2].astype(int) == cid
            if not sel.any():
                continue
            color = CLASS_RGB[cid].tolist()
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if dx * dx + dy * dy > r * r:
                        continue
                    xs = np.clip(px[sel] + dx, 0, w - 1)
                    ys = np.clip(py[sel] + dy, 0, h - 1)
                    canvas[ys, xs] = color
    legend = canvas.copy()
    for i, name in enumerate(CLASS_NAMES.values()):
        y0 = 8 + i * 18
        cv2.rectangle(legend, (8, y0), (24, y0 + 12), CLASS_RGB[i + 1].tolist(), -1)
        cv2.putText(legend, name, (30, y0 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(legend, title, (8, legend.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), cv2.cvtColor(legend, cv2.COLOR_RGB2BGR))


def render_zoom(tile, inst, cls, out_path, title):
    """Side-by-side: raw H&E tile and the same tile with class colours + contours."""
    base = tile.copy()
    if inst is not None and inst.max() > 0:
        colour = CLASS_RGB[np.clip(cls, 0, 5)]
        overlay = base.copy()
        fg = inst > 0
        overlay[fg] = (0.45 * colour[fg] + 0.55 * base[fg]).astype(np.uint8)
        bound = cv2.morphologyEx((fg * 255).astype(np.uint8), cv2.MORPH_GRADIENT,
                                 np.ones((3, 3), np.uint8)) > 0
        overlay[bound] = (20, 20, 20)
    else:
        overlay = base
    gap = np.full((base.shape[0], 8, 3), 255, np.uint8)
    pair = np.hstack([base, gap, overlay])
    pair = cv2.resize(pair, (int(pair.shape[1] * 0.72), int(pair.shape[0] * 0.72)),
                      interpolation=cv2.INTER_AREA)
    cv2.putText(pair, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "result" / "tcga_preview"))
    ap.add_argument("--mpp", type=float, default=TARGET_MPP, help="working scale")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max-tiles", type=int, default=0, help="stop after N tissue tiles")
    ap.add_argument("--batch-size", type=int, default=8, help="cellpose internal batch")
    ap.add_argument("--bsize", type=int, default=256, help="cellpose tile size inside eval")
    ap.add_argument("--nuc-train-px", type=float, default=24.0,
                    help="nucleus size the model was trained on (PanNuke 256 px patch)")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"],
                    help="forward-pass precision")
    ap.add_argument("--save-mask", action="store_true",
                    help="store per-tile uint16 labels + classes as <stem>_masks.zip")
    ap.add_argument("--workers", type=int, default=1,
                    help="CPU threads for the nucleus tables and mask compression; "
                         "measured slower above 1, the main loop is GPU bound")
    ap.add_argument("--ctx", type=int, default=128,
                    help="context ring width; must keep CORE+2*CTX a multiple of 256 "
                         "(cellpose pads to bsize, and off-size rings shift border nuclei)")
    ap.add_argument("--tf32", action="store_true",
                    help="enable TF32 matmul (measured: identical AP, 15%% slower here)")
    args = ap.parse_args()

    global CTX
    CTX = args.ctx

    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.slide).stem.split(".")[0]

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    slide = openslide.OpenSlide(args.slide)
    mpp0 = float(slide.properties["openslide.mpp-x"])
    ds = args.mpp / mpp0
    print(f">>> {stem}: {slide.dimensions[0]}x{slide.dimensions[1]} mpp={mpp0:.4f} "
          f"-> ds={ds:.3f} on {device}", flush=True)

    t0 = time.time()
    keep, block, thumb, (w_t, h_t), (nx, ny) = tissue_grid(slide, ds)
    tiles = [(nx_i * CORE, ny_i * CORE) for ny_i in range(ny) for nx_i in range(nx) if keep[ny_i, nx_i]]
    print(f">>> tissue grid {nx}x{ny}, {len(tiles)} tiles kept "
          f"(mask {time.time()-t0:.1f}s)", flush=True)
    if args.max_tiles:
        tiles = tiles[: args.max_tiles]

    model, pretrained = load_model(device)
    print(f">>> weights loaded, diam_mean={float(model.net.diam_mean):.1f}", flush=True)
    physical = NUC_UM / args.mpp
    # cellpose scales each tile so that the nucleus lands at diam_mean (30 px).
    # Training patches put nuclei at ~24 px, so scale to that instead: the model
    # sees what it learned on and the tile is processed 36% smaller.
    diameter = physical * 30.0 / args.nuc_train_px
    print(f">>> physical nucleus {physical:.2f} px, scaled for {args.nuc_train_px:.0f} px "
          f"training size -> diameter={diameter:.2f}", flush=True)

    out = CORE + 2 * CTX
    nuclei = []
    best = (0, None, None, None)      # densest tile, for the zoom render
    mask_zip = None
    if args.save_mask:
        # entries arrive already deflated, so the archive must not recompress
        mask_zip = zipfile.ZipFile(out_dir / f"{stem}_masks.zip", "w", zipfile.ZIP_STORED)
    pool = ThreadPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    inflight = []
    max_inflight = max(1, args.workers) * 2

    def collect(res):
        rows, blob, name = res
        nuclei.extend(rows)
        if blob is not None and mask_zip is not None:
            mask_zip.writestr(name, blob)

    def drain(limit):
        while len(inflight) > limit:
            collect(inflight.pop(0).result())

    t1 = time.time()
    for k, (x_t, y_t) in enumerate(tiles):
        tile = read_tile(slide, x_t, y_t, ds, out)
        inst, cls = infer_tile(model, tile, diameter, args.batch_size, args.bsize, args.dtype)
        if inst is not None:
            n_here = int(inst.max())
            if n_here > best[0]:
                best = (n_here, tile, inst, cls)
            job = (inst, cls, x_t, y_t, ds, out, mask_zip is not None)
            if pool is not None:
                inflight.append(pool.submit(process_tile, *job))
                drain(max_inflight)
            else:
                collect(process_tile(*job))
        if (k + 1) % 5 == 0 or k == 0:
            el = time.time() - t1
            print(f"  tile {k+1}/{len(tiles)}  {el/(k+1):.1f}s/tile  "
                  f"nuclei={len(nuclei)}", flush=True)

    if pool is not None:
        drain(0)
        pool.shutdown()

    print(f">>> inference done in {time.time()-t1:.0f}s, {len(nuclei)} nuclei", flush=True)
    if mask_zip is not None:
        mask_zip.close()

    table_path = out_dir / f"{stem}_nuclei.csv"
    with open(table_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_px", "y_px", "class_id", "class_name", "area_um2"])
        for x, y, cid, area in nuclei:
            w.writerow([f"{x:.1f}", f"{y:.1f}", cid, CLASS_NAMES[cid], f"{area:.1f}"])

    render_overview(thumb, nuclei, out_dir / f"{stem}_overview.png",
                    f"{stem}  |  {len(nuclei)} nuclei  |  {args.mpp} um/px",
                    slide.dimensions[0], slide.dimensions[1])

    if best[1] is not None:
        i, tile, inst, cls = best
        render_zoom(tile, inst, cls, out_dir / f"{stem}_zoom.png",
                    f"densest tile: {i if i else 0} nuclei  |  left: H&E   right: class map")

    counts = {CLASS_NAMES[c]: sum(1 for r in nuclei if r[2] == c) for c in range(1, 6)}
    summary = {
        "slide": str(args.slide), "mpp": mpp0, "working_mpp": args.mpp,
        "tiles_kept": len(tiles), "nuclei": len(nuclei),
        "class_counts": counts,
        "seconds": round(time.time() - t0, 1),
        "dtype": args.dtype,
        # run parameters: without these a table cannot be reproduced or compared
        "diameter": round(diameter, 3),
        "nuc_train_px": args.nuc_train_px,
        "core": CORE, "ctx": CTX, "min_tissue": MIN_TISSUE,
        "bsize": args.bsize, "batch_size": args.batch_size,
        "table": str(table_path),
    }
    if mask_zip is not None:
        mask_path = out_dir / f"{stem}_masks.zip"
        summary["masks"] = str(mask_path)
        summary["masks_mb"] = round(mask_path.stat().st_size / 1e6, 1)
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    slide.close()


if __name__ == "__main__":
    main()
