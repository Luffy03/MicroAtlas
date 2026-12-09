"""Build a patient-level 5-fold split over the typed NucSeg patches.

PanNuke's cv5 split (make_pannuke_cv5_folds.py) deals single patches round-robin
and is safe there because every PanNuke patch is an independent field of view.
NucSeg is not: its 1,706 tiles come from 91 annotated Regions on 21 WSIs from 18
patients, ids inside a Region are shared between tiles, and a nucleus on a region
border is the *same* annotation in two tiles. A patch-level split would therefore
put the same cells, the same stain and the same scanner field on both sides.

The authors' own Train/Val directory is exactly that mistake: 60 of 91 Regions
have tiles on both sides and 17 of 21 WSIs straddle the boundary, so their Val
patches are not unseen tissue. This script splits on patient instead, which is
also the unit HoVer-Net-style cross-validation is usually reported over.

Two constraints, in order:
  1. no patient appears in two folds;
  2. the five 20x patients are dealt one per fold, so every fold carries a 20x
     measurement rather than leaving two folds 40x-only (nuclei are 3-4x smaller
     in pixels at 20x, which is a real second task);
  3. the 13 40x patients then go to the currently lightest fold by nucleus count
     (LPT greedy), which lands the five folds within ~1% of each other.

Input:  src/he/data/nucseg_typed/patches.csv  (stem,wsi,region,tile,src_split,n_nuclei)
        src/he/data/nucseg/NucSeg_PatientID.csv (image.name;patientID;resolution)
Output: src/he/data/nucseg_typed/cv5_folds.csv (stem,wsi,patient,resolution,fold)

    python src/he/code/make_nucseg_cv5_folds.py [--n-folds 5]
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "nucseg_typed" / "patches.csv"
PID = ROOT / "data" / "nucseg" / "NucSeg_PatientID.csv"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", default=str(META))
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "data" / "nucseg_typed" / "cv5_folds.csv"))
    args = ap.parse_args()

    patient = {}
    with open(PID) as f:
        for row in csv.DictReader(f, delimiter=";"):
            patient[row["image.name"]] = (row["patientID"], row["resolution"])

    patches = []
    with open(args.meta) as f:
        for row in csv.DictReader(f):
            pid, res = patient[row["wsi"]]
            patches.append({**row, "patient": pid, "resolution": res})
    if not patches:
        raise SystemExit(f"no rows in {args.meta}; run prepare_nucseg_typed.py first")

    load = defaultdict(int)
    res_of = {}
    for p in patches:
        load[p["patient"]] += int(p["n_nuclei"])
        res_of[p["patient"]] = p["resolution"]
    pats = sorted(load)
    print(f">>> {len(patches)} patches / {len({p['wsi'] for p in patches})} WSIs / "
          f"{len({(p['wsi'], p['region']) for p in patches})} Regions / {len(pats)} patients")
    missing = [q for q in pats if load[q] == 0]
    if missing:
        print(f"  !! 病人核数为 0: {missing}")

    fold_of = {}
    cur = [0] * args.n_folds
    # 1. one 20x patient per fold, heaviest first, so no fold is 20x-blind
    small = sorted((q for q in pats if res_of[q] == "20x"), key=lambda q: -load[q])
    if len(small) > args.n_folds:
        raise SystemExit(f"{len(small)} 20x patients do not fit {args.n_folds} folds")
    for k, q in enumerate(small):
        fold_of[q] = k
        cur[k] += load[q]
    # 2. 40x patients: LPT into the lightest fold
    for q in sorted((p for p in pats if p not in fold_of), key=lambda q: -load[q]):
        k = int(np.argmin(cur))
        fold_of[q] = k
        cur[k] += load[q]

    # 3. expand to patches, keeping every patch of a patient in its fold
    for p in patches:
        p["fold"] = fold_of[p["patient"]]
    patches.sort(key=lambda p: p["stem"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem", "wsi", "patient", "resolution", "fold"])
        for p in patches:
            w.writerow([p["stem"], p["wsi"], p["patient"], p["resolution"], p["fold"]])

    total = sum(load.values())
    print(f">>> {len(patches)} patches -> {out}")
    print(f"  {'fold':<6}{'人':>4}{'patch':>7}{'核':>7}{'占比%':>7}   {'20x核%':>7}  patients")
    for k in range(args.n_folds):
        g = [p for p in patches if p["fold"] == k]
        nn = sum(int(p["n_nuclei"]) for p in g)
        n20 = sum(int(p["n_nuclei"]) for p in g if p["resolution"] == "20x")
        ps = sorted({p["patient"] for p in g})
        print(f"  {k:<6}{len(ps):>4}{len(g):>7}{nn:>7}{100*nn/total:>7.1f}   "
              f"{100*n20/max(nn,1):>7.1f}  {','.join(ps)}")

    # guards: no unit that shares annotation or field of view may cross a fold
    region_fold, wsi_fold, pat_fold = (defaultdict(set) for _ in range(3))
    for p in patches:
        region_fold[(p["wsi"], p["region"])].add(p["fold"])
        wsi_fold[p["wsi"]].add(p["fold"])
        pat_fold[p["patient"]].add(p["fold"])
    bad = [k for k, v in region_fold.items() if len(v) > 1]
    bad_wsi = [k for k, v in wsi_fold.items() if len(v) > 1]
    bad_pat = [k for k, v in pat_fold.items() if len(v) > 1]
    print(f"  跨折的单位: {len(bad_pat)} 病人 / {len(bad_wsi)} WSI / {len(bad)} Region"
          f"{'  -> 全部单折，无泄漏' if not (bad_pat or bad_wsi or bad) else '  -> 有泄漏!'}")
    if bad_pat or bad_wsi or bad:
        raise SystemExit("patient-level split failed")

    # why the shipped Train/Val cannot be reused
    src_by_wsi = defaultdict(set)
    src_by_region = defaultdict(set)
    for p in patches:
        src_by_wsi[p["wsi"]].add(p["src_split"])
        src_by_region[(p["wsi"], p["region"])].add(p["src_split"])
    print(f"  作者 Train/Val: {sum(1 for v in src_by_region.values() if len(v) > 1)}"
          f"/{len(src_by_region)} Region 跨侧, {sum(1 for v in src_by_wsi.values() if len(v) > 1)}"
          f"/{len(src_by_wsi)} WSI 跨侧")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
