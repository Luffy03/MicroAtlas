"""Freeze a slide-level manifest for the Fig5 H&E cohort and enforce the
tumour-slide rule (TCGA sample codes 01/06 in, 11 out).

Why this exists: the local colorectal cohort contains 55 `11` (solid tissue
normal) slides and 1 `06` (metastatic) slide next to the 541 primary tumour
slides. Counting them as tumour slides changes the denominator of every
patient-level proportion, so the filter has to live in a table, not in memory.

Sample code is the 4th barcode field:
  01 primary solid tumour, 06 metastatic, 11 solid tissue normal.

The manifest records the physical scale of every slide (open via openslide),
because revision_plan 4.5.5 processes at 0.5 um/px and drops slides whose MPP
cannot be verified. No MPP is guessed here.

Outputs (src/he/data/manifests/):
  slides_master.csv          one row per slide file, all sources
  slide_selection.csv        one slide per patient, deterministic, tumour only
  manifest_summary.json      counts and exclusion reasons
"""

import csv
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import openslide

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "manifests"

SOURCES = {
    "local_agent": RAW / "agent_tcga_he_wsi" / "slides",
    "nas_COAD": RAW / "tcga_wsi_nas" / "COAD",
    "nas_STAD": RAW / "tcga_wsi_nas" / "STAD",
    "nas_UCEC": RAW / "tcga_wsi_nas" / "UCEC",
    "nas_CESC": RAW / "tcga_wsi_nas" / "CESC",
}
BARCODE = re.compile(r"^(TCGA-\w{2}-\w{4})-(\d{2})([A-Z])")
# ...-<sample code><vial>-<portion>-<slide type>.svs, e.g. 01Z-00-DX1 or 01A-01-TS1
SLIDE_KIND = re.compile(r"-\d{2}[A-Z]-\d{2}-([A-Z]{2}[A-Z0-9])\.")
TUMOUR_CODES = {"01": "primary", "06": "metastatic"}
NORMAL_CODES = {"11": "normal"}
# DX = FFPE diagnostic section, TS/BS = frozen tissue section. Mixing the two
# inside one cohort is a staining/cutting batch difference, so DX is preferred
# when a patient has both.


def project_map():
    """Patient -> TCGA project, so COAD and READ can be split inside the mixed
    colorectal folder (barcodes alone cannot tell them apart)."""
    path = RAW / "agent_tcga_omics_survival" / "tcga_pancan_survival_xena_S1_patient.tsv"
    mapping = {}
    if not path.exists():
        return mapping
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
        i_pat = header.index("_PATIENT")
        i_dis = header.index("cancer type abbreviation")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(i_pat, i_dis):
                continue
            mapping[parts[i_pat]] = parts[i_dis]
    return mapping


def slide_header(path: Path):
    try:
        s = openslide.OpenSlide(str(path))
        props = s.properties
        rec = {
            "width_px": s.dimensions[0],
            "height_px": s.dimensions[1],
            "level_count": s.level_count,
            "mpp_x": props.get("openslide.mpp-x", ""),
            "mpp_y": props.get("openslide.mpp-y", ""),
            "objective_power": props.get("openslide.objective-power", ""),
            "vendor": props.get("openslide.vendor", ""),
            "read_error": "",
        }
        s.close()
        return rec
    except Exception as exc:  # unreadable slide stays in the table, flagged
        return {"width_px": "", "height_px": "", "level_count": "",
                "mpp_x": "", "mpp_y": "", "objective_power": "", "vendor": "",
                "read_error": str(exc)[:120]}


def collect():
    patients = project_map()
    rows = []
    for source, root in SOURCES.items():
        if not root.exists():
            print(f"missing source dir: {root}")
            continue
        files = sorted(p for p in root.rglob("*.svs"))
        for path in files:
            m = BARCODE.match(path.name)
            patient = m.group(1) if m else ""
            code = m.group(2) if m else ""
            vial = m.group(3) if m else ""
            st = path.stat()
            if source == "local_agent":
                proj = patients.get(patient, "")
                cohort = {"COAD": "COAD", "READ": "READ"}.get(proj, proj or "CRAD_unknown")
            else:
                cohort = source.split("_", 1)[1]
            kind = SLIDE_KIND.search(path.name)
            kind = kind.group(1) if kind else "unknown"
            rows.append({
                "source": source,
                "cohort": cohort,
                "patient_id": patient,
                "sample_code": code,
                "sample_role": TUMOUR_CODES.get(code) or NORMAL_CODES.get(code) or "other",
                "vial": vial,
                "slide_kind": kind,
                "strategy": "diagnostic" if kind.startswith("DX") else (
                    "frozen" if kind[:2] in {"TS", "BS", "MS"} else "unknown"),
                "file_name": path.name,
                "path": str(path),
                "file_size_bytes": st.st_size,
                "mtime": datetime.fromtimestamp(st.st_mtime, timezone.utc).strftime("%Y-%m-%d"),
            })
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = collect()
    print(f"slides found: {len(rows)}", flush=True)

    with ThreadPoolExecutor(max_workers=12) as pool:
        headers = list(pool.map(lambda r: slide_header(Path(r["path"])), rows))
    for row, head in zip(rows, headers):
        row.update(head)

    # Duplicate patients across the local copy and the NAS copy.
    seen = {}
    for row in rows:
        seen.setdefault(row["patient_id"], set()).add(row["source"])
    for row in rows:
        others = sorted(seen[row["patient_id"]] - {row["source"]})
        row["also_in"] = "|".join(others)

    for row in rows:
        reasons = []
        if row["sample_role"] == "normal":
            reasons.append("normal_tissue_11")
        elif row["sample_role"] != "primary" and row["sample_role"] != "metastatic":
            reasons.append("not_tumour_code")
        if row["read_error"]:
            reasons.append("unreadable")
        if not (row["mpp_x"] and row["mpp_y"]):
            reasons.append("mpp_missing")
        row["include"] = 0 if reasons else 1
        row["exclude_reason"] = "|".join(reasons)

    fields = ["source", "cohort", "patient_id", "sample_code", "sample_role", "vial",
              "slide_kind", "strategy", "file_name", "path", "file_size_bytes", "mtime",
              "width_px", "height_px", "level_count", "mpp_x", "mpp_y",
              "objective_power", "vendor", "read_error", "also_in",
              "include", "exclude_reason"]
    with open(OUT / "slides_master.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # One slide per patient: diagnostic FFPE beats frozen section, primary beats
    # metastatic, finer MPP beats coarser, then file name for determinism.
    # Nothing here looks at outcomes or molecular labels.
    ranked = [r for r in rows if r["include"] == 1]
    ranked.sort(key=lambda r: (r["patient_id"],
                               0 if r["strategy"] == "diagnostic" else 1,
                               0 if r["sample_role"] == "primary" else 1,
                               float(r["mpp_x"]), r["file_name"]))
    chosen, taken = [], set()
    for row in ranked:
        key = (row["cohort"], row["patient_id"])
        if key in taken:
            continue
        taken.add(key)
        chosen.append(row)

    sel_fields = ["cohort", "patient_id", "source", "file_name", "path", "sample_role",
                  "slide_kind", "strategy", "mpp_x", "mpp_y", "width_px", "height_px", "also_in"]
    with open(OUT / "slide_selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sel_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(chosen)

    summary = {"slides_total": len(rows), "included_total": sum(r["include"] for r in rows),
               "by_source": {}, "by_strategy": {}, "excluded": {}, "selected_patients": {}}
    for row in rows:
        summary["by_source"].setdefault(row["source"], {"slides": 0, "include": 0})
        summary["by_source"][row["source"]]["slides"] += 1
        summary["by_source"][row["source"]]["include"] += row["include"]
        key = f"{row['source']}|{row['strategy']}"
        summary["by_strategy"][key] = summary["by_strategy"].get(key, 0) + 1
        if row["exclude_reason"]:
            for reason in row["exclude_reason"].split("|"):
                summary["excluded"][reason] = summary["excluded"].get(reason, 0) + 1
    for row in chosen:
        summary["selected_patients"][row["cohort"]] = \
            summary["selected_patients"].get(row["cohort"], 0) + 1
    (OUT / "manifest_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
