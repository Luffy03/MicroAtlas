"""Patient-level composition table: what the frozen H&E model measured, per patient.

One patient, one selected diagnostic slide (slide_selection.csv), so the patient
value is the sum of that slide's nucleus counts, not an average of tile
percentages -- revision_plan 4.5.5 forbids letting tile sampling weight patients
differently. The denominator `n_all` keeps Dead and the five-class total as is:
nothing is dropped and renormalised.

This table carries measurements and endpoint *presence* only. MSI/PFI values and
the age/stage covariates stay in their source files and are joined in
analyze_cohort.py, so a change of endpoint rule never touches the imaging side.

Whatever cohorts the slide manifest holds are aggregated; it is
build_tissue_manifest.py that decides which cohorts enter (currently COAD).

Usage
  python src/he/code/build_patient_features.py

Inputs
  HE/result/tcga_tissue_manifest.csv      (build_tissue_manifest.py)
  src/he/data/manifests/tcga_case_manifest.csv (endpoint coverage per patient)

Output
  HE/result/tcga_patient_features.csv
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "result"
MANIFEST = ROOT / "data" / "manifests"
CLASSES = ("Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial")


def fnum(v, default=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def main():
    slides = list(csv.DictReader(open(RESULT / "tcga_tissue_manifest.csv")))
    case = {r["patient_id"]: r for r in
            csv.DictReader(open(MANIFEST / "tcga_case_manifest.csv"))}

    per_patient = {}
    for s in slides:
        per_patient.setdefault((s["cohort"], s["patient_id"]), []).append(s)

    rows = []
    orphans = []
    for (cohort, pid), group in sorted(per_patient.items()):
        n_all = sum(int(s["nuclei"]) for s in group)
        row = {
            "cohort": cohort,
            "patient_id": pid,
            "n_slides": len(group),
            "stems": ";".join(s["stem"] for s in group),
            "nuclei": n_all,
            "tile_area_um2": round(sum(fnum(s["tile_area_um2"], 0.0) for s in group), 1),
            "area_kind": group[0]["area_kind"],
            "nuclei_per_mm2": round(
                n_all / (sum(fnum(s["tile_area_um2"], 0.0) for s in group) / 1e6), 1),
            "working_mpp": ";".join(sorted({s["working_mpp"] for s in group})),
        }
        for c in CLASSES:
            n = sum(int(s[f"n_{c}"]) for s in group)
            row[f"n_{c}"] = n
            row[f"f_{c}"] = round(n / n_all, 5)
        # the main feature, written out so downstream code cannot drift on the name
        row["f_inflammatory_pct"] = round(100.0 * row["f_Inflammatory"], 3)

        m = case.get(pid)
        if m is None:
            orphans.append(pid)
            row.update(has_tumour_slide="", in_msi="", msi_status="",
                       MSI_SCORE_MANTIS="", in_rna="", in_pfi="", dropped_for_scale="")
        else:
            row.update(has_tumour_slide=m["has_tumour_slide"], in_msi=m["in_msi"],
                       msi_status=m["msi_status"],
                       MSI_SCORE_MANTIS=m["MSI_SCORE_MANTIS"], in_rna=m["in_rna"],
                       in_pfi=m["in_pfi"], dropped_for_scale=m["dropped_for_scale"])
        rows.append(row)

    out = RESULT / "tcga_patient_features.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f">>> {len(rows)} patients -> {out}")
    for c in sorted({r["cohort"] for r in rows}):
        sub = [r for r in rows if r["cohort"] == c]
        vals = sorted(r["f_inflammatory_pct"] for r in sub)
        def q(p):
            return vals[min(len(vals) - 1, int(p * len(vals)))]
        print(f"  {c}: n={len(sub)}  f_inflammatory% median={q(0.5):.2f} "
              f"IQR={q(0.25):.2f}-{q(0.75):.2f} range={vals[0]:.2f}-{vals[-1]:.2f}")
    if orphans:
        print(f"!! {len(orphans)} patients with no case-manifest row "
              f"(endpoints blank): {orphans[:5]}")
    multi = [r for r in rows if r["n_slides"] > 1]
    if multi:
        print(f"!! {len(multi)} patients with more than one slide: "
              f"{[r['patient_id'] for r in multi][:5]}")


if __name__ == "__main__":
    main()
