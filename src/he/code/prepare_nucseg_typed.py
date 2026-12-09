"""Convert the NucSeg archive into the label format train_pannuke_typed.py eats.

The archive ships one .npy per patch in three parallel directories
(RawImages / InstanceMaps / ClassMaps, under Train and Val). The training script
instead wants, per patch, an RGB `<stem>.tif` (256x256x3 uint8, like PanNuke's)
and a 5-channel `<stem>_flows_typed.tif` float32 laid out as

    [instance labels, class map, foreground, flowY, flowX]

which is exactly what prepare_pannuke_typed_flows.py writes for PanNuke, so this
output is format-compatible rather than a second pipeline: point --img-dir and
--flow-dir at these directories and the trainer, the --holdout-file CSV and the
AP scorer all work unchanged.

Two archive quirks the conversion has to absorb:

  * Instance ids are numbered per annotated Region, not per patch: 1693/1706
    patches have max(id) != #unique id. `dynamics.labels_to_flows` calls
    fastremap.renumber internally, so pushing the raw ids through it compacts
    them to 1..N the way the evaluator expects. The class map is per pixel and
    does not follow the renumbering, so it is inserted unchanged.
  * A nucleus sitting on a tile border is annotated once but shows up in two
    tiles (6,208 of the 47,498 patch-level instances). It is kept as-is: each
    tile really does contain only its own half, which is all any model could
    predict from that crop.

The flow recipe is pinned by construction: recomputing PanNuke's existing
`*_mask_flows.tif` from `*_mask.tif` with the same call reproduces all four
channels byte-for-byte (verified), so PanNuke and NucSeg labels come off one code
path.

Per-class nucleus counts are tallied with the same majority vote the audit used
(class ids 1..5 only, background pixels inside a nucleus never win), so the
summary here should reproduce the archive's 47,498 / 3148-12276-3274-11560-17240.

Usage:
  python src/he/code/prepare_nucseg_typed.py --jobs 16
"""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import tifffile
import torch

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "nucseg" / "raw" / "NucSeg_OriginalFormat"
IMG_DIR = ROOT / "data" / "raw" / "nucseg_tifs" / "train"
FLOW_DIR = ROOT / "data" / "nucseg_typed" / "flows"
META = ROOT / "data" / "nucseg_typed" / "patches.csv"
SPLITS = ("Train", "Val")
CLASS_NAMES = ["granulocyte", "lymphocyte", "plasma", "stromal", "tumor"]
ADVERTISED = [3135, 12263, 3271, 11526, 17197]


def list_stems():
    """Stems present in all three directories of a split, plus the per-split sets."""
    sets = {}
    for sp in SPLITS:
        if not (ARCHIVE / sp / "RawImages").is_dir():
            continue
        keep = None
        for d in ("RawImages", "InstanceMaps", "ClassMaps"):
            got = {p.stem for p in (ARCHIVE / sp / d).glob("*.npy")
                   if not p.name.startswith(".")}
            keep = got if keep is None else keep & got
        sets[sp] = keep
    src = {s: sp for sp in SPLITS for s in sets.get(sp, set())}
    return sorted(src), src, {k: len(v) for k, v in sets.items()}


def parse_stem(stem):
    """'nucseg_10_Region3_tile1' -> ('nucseg_10', 3, 1)."""
    head, rest = stem.split("_Region")
    region, tile = rest.split("_tile")
    return head, int(region), int(tile)


def work(job):
    """Convert one patch. Returns a stats dict, or an error string."""
    stem, src_split, img_dir, flow_dir, overwrite = job
    torch.set_num_threads(1)
    src_dir = ARCHIVE / src_split
    img = np.load(src_dir / "RawImages" / f"{stem}.npy")
    inst = np.load(src_dir / "InstanceMaps" / f"{stem}.npy").astype(np.int32)
    cls = np.load(src_dir / "ClassMaps" / f"{stem}.npy").astype(np.int32)
    if img.shape != (256, 256, 3) or inst.shape != (256, 256) or cls.shape != (256, 256):
        return f"{stem}: unexpected shapes {img.shape}/{inst.shape}/{cls.shape}"
    if img.dtype != np.uint8:
        return f"{stem}: RawImages dtype {img.dtype}, expected uint8"

    dst_flow = Path(flow_dir) / f"{stem}_flows_typed.tif"
    dst_img = Path(img_dir) / f"{stem}.tif"
    written = False
    if overwrite or not (dst_flow.exists() and dst_img.exists()):
        from cellpose import dynamics

        flows = dynamics.labels_to_flows([inst[None].astype(np.uint16)],
                                         device=torch.device("cpu"))[0]
        typed = np.concatenate((flows[[0]], cls[np.newaxis].astype(np.float32),
                                flows[1:]), axis=0)
        tifffile.imwrite(dst_flow, typed.astype(np.float32), compression="zlib")
        tifffile.imwrite(dst_img, img, imagej=False)
        written = True

    # read back what is on disk so the tally describes the actual training labels
    lbl = tifffile.imread(dst_flow)
    if lbl.shape != (5, 256, 256):
        return f"{stem}: typed flow has {lbl.shape}, expected (5, 256, 256)"
    inst2 = lbl[0].astype(np.int32)
    ids = np.unique(inst2)
    n = int(len(ids) - 1)
    if int(inst2.max()) != n:
        return f"{stem}: ids on disk not contiguous ({n} unique, max {int(inst2.max())})"

    joint = None
    winners = []
    if n:
        joint = np.bincount(inst2.ravel() * 8 + cls.ravel(),
                             minlength=(n + 1) * 8)[8:(n + 1) * 8].reshape(n, 8)
        winners = joint[:, 1:6].argmax(1) + 1
    return {
        "stem": stem, "written": written, "n": n,
        "nuclei_px": int(joint[:, 1:6].sum()) if n else 0,
        "cls_px_off_inst": int(((cls > 0) & (inst2 == 0)).sum()),
        "inst_px_no_cls": int(((cls == 0) & (inst2 > 0)).sum()),
        "winners": winners,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--img-dir", default=str(IMG_DIR))
    ap.add_argument("--flow-dir", default=str(FLOW_DIR))
    ap.add_argument("--meta", default=str(META))
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="convert only the first N patches (debug)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    stems, src_of, archive_counts = list_stems()
    if not stems:
        raise SystemExit(f"no aligned patches under {ARCHIVE}")
    print(f">>> {len(stems)} patches in the archive: {archive_counts}")
    if args.limit:
        stems = stems[:args.limit]
    Path(args.img_dir).mkdir(parents=True, exist_ok=True)
    Path(args.flow_dir).mkdir(parents=True, exist_ok=True)

    jobs = [(s, src_of[s], args.img_dir, args.flow_dir, args.overwrite) for s in stems]
    t0, done, errors, written = time.time(), 0, [], 0
    nuc_total = nuclei_px = cls_off = inst_no = 0
    per_class = np.zeros(len(CLASS_NAMES) + 1, dtype=np.int64)
    rows, areas = [], []
    with mp.Pool(max(1, args.jobs)) as pool:
        for res in pool.imap_unordered(work, jobs, chunksize=8):
            done += 1
            if isinstance(res, str):
                errors.append(res)
                continue
            if res["written"]:
                written += 1
            nuc_total += res["n"]
            nuclei_px += res["nuclei_px"]
            cls_off += res["cls_px_off_inst"]
            inst_no += res["inst_px_no_cls"]
            if res["n"]:
                per_class += np.bincount(res["winners"], minlength=len(CLASS_NAMES) + 1)
                areas.append(res["nuclei_px"] / res["n"])
            wsi, region, tile = parse_stem(res["stem"])
            rows.append((res["stem"], wsi, region, tile, src_of[res["stem"]], res["n"]))
            if done % 200 == 0:
                print(f"  {done}/{len(jobs)}  {time.time()-t0:.0f}s", flush=True)

    meta = Path(args.meta)
    meta.parent.mkdir(parents=True, exist_ok=True)
    with open(meta, "w") as f:
        f.write("stem,wsi,region,tile,src_split,n_nuclei\n")
        for r in sorted(rows):
            f.write(",".join(str(x) for x in r) + "\n")

    summary = {
        "patches_in_archive": archive_counts,
        "patches_listed": len(rows),
        "newly_written": written,
        "n_errors": len(errors),
        "errors": errors[:20],
        "nuclei_total": nuc_total,
        "nuclei_per_class": dict(zip(CLASS_NAMES, per_class[1:].tolist())),
        "advertised_per_class": dict(zip(CLASS_NAMES, ADVERTISED)),
        "mean_nucleus_px": round(float(np.mean(areas)), 1) if areas else None,
        "class_px_outside_instance": cls_off,
        "instance_px_without_class": inst_no,
        "class_names": CLASS_NAMES,
        "images": str(Path(args.img_dir)),
        "flows": str(Path(args.flow_dir)),
        "meta": str(meta),
        "seconds": round(time.time() - t0, 1),
    }
    (Path(args.flow_dir) / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
