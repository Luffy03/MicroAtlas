"""Per-slide QC table for the TCGA H&E cohort, straight from the inference summary.

infer_tcga_wsi.py already writes <stem>_summary.json last, so its presence is the
completion flag and its content (class counts, tiles, working scale) is everything
needed for the slide-level bookkeeping revision_plan 4.5.7 asks for. This script
only reads summaries; it never touches a slide or a GPU, so it can run while the
workers are still filling the queue.

Nuclei are also counted in <stem>_nuclei.csv and must agree with the summary:
`sum(class_counts)` is computed from the same list that was written to the table,
so a mismatch means a truncated table (plan 4.5.8 acceptance check 3).

Evaluable area. The Otsu tissue mask lives only inside the inference run; the
summary keeps how many tiles passed the 5% test, not how much of each tile was
tissue. `tile_area_um2` is therefore the tile-grid footprint (tiles x 1024^2 x
working_mpp^2), an upper bound on evaluable tissue, and `area_kind` says so.
Nucleus density is reported against that footprint; proportions are unaffected.

Usage
  python src/he/code/build_tissue_manifest.py [--cohorts COAD]

Only the cohorts named by --cohorts are tabulated. STAD and UCEC are paused in
slide_worker.py with a handful of slides finished; tabulating them would put
half-measured cohorts into every downstream table, so they stay on disk and out
of the CSV until they are resumed.

Output
  HE/result/tcga_tissue_manifest.csv
"""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial")


def parse_dir(name):
    """`COAD_TCGA-A6-2681` -> ("COAD", "TCGA-A6-2681")."""
    cohort, _, pid = name.partition("_")
    return cohort, pid


def table_rows(path):
    """Data rows in a nucleus table, read as a byte count rather than parsed."""
    with open(path, "rb") as f:
        n = sum(1 for _ in f)
    return max(n - 1, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "result" / "tcga_full"))
    ap.add_argument("--cohorts", default="COAD",
                    help="comma list to tabulate; other cohorts stay out of the table")
    ap.add_argument("--out", default=str(ROOT / "result" / "tcga_tissue_manifest.csv"))
    args = ap.parse_args()

    allowed = {c.strip() for c in args.cohorts.split(",") if c.strip()}
    rows = []
    skipped = 0
    for sp in sorted(Path(args.root).glob("*/*_summary.json")):
        cohort, pid = parse_dir(sp.parent.name)
        if cohort not in allowed:
            skipped += 1
            continue
        s = json.loads(sp.read_text())
        counts = s["class_counts"]
        n_all = sum(counts.values())
        if n_all == 0:
            print(f"!! {pid}: summary reports 0 nuclei, skipped", flush=True)
            continue
        stem = sp.name[: -len("_summary.json")]
        table = sp.parent / f"{stem}_nuclei.csv"
        n_tab = table_rows(table) if table.exists() else -1
        tiles = s["tiles_kept"]
        mpp = s["working_mpp"]
        core = s.get("core", 1024)
        area_um2 = tiles * core * core * mpp * mpp
        row = {
            "cohort": cohort,
            "patient_id": pid,
            "stem": stem,
            "mpp": s["mpp"],
            "working_mpp": mpp,
            "tiles_kept": tiles,
            "tile_area_um2": round(area_um2, 1),
            "area_kind": "tile_footprint",
            "nuclei": n_all,
            "table_rows": n_tab,
            "table_matches_summary": int(n_tab == n_all),
            "nuclei_per_mm2": round(n_all / (area_um2 / 1e6), 1),
            "nuclei_per_tile": round(n_all / tiles, 1) if tiles else "",
            "seconds": s.get("seconds", ""),
            "dtype": s.get("dtype", ""),
        }
        for c in CLASSES:
            row[f"n_{c}"] = counts.get(c, 0)
            row[f"f_{c}"] = round(counts.get(c, 0) / n_all, 5)
        rows.append(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    bad = [r for r in rows if not r["table_matches_summary"]]
    print(f">>> {len(rows)} slides -> {out}")
    if skipped:
        print(f"  left out {skipped} finished slides of cohorts not requested "
              f"({args.cohorts}): their products stay on disk, unused")
    for c in sorted({r["cohort"] for r in rows}):
        sub = [r for r in rows if r["cohort"] == c]
        print(f"  {c}: {len(sub)} slides, "
              f"{sum(r['nuclei'] for r in sub):,} nuclei")
    if bad:
        print(f"!! {len(bad)} slides whose nuclei.csv disagrees with summary: "
              f"{[r['patient_id'] for r in bad][:8]}")
    print(f"  area_kind=tile_footprint: tissue mask is not persisted, so the "
          f"footprint is an upper bound on evaluable tissue")


if __name__ == "__main__":
    main()
