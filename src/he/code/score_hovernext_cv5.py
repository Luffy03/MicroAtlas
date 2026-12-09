"""Predict + score all five Hover-NeXt CV5 folds on available GPUs.

Runs two phases per fold:
  1. Inference (predict_hovernext_cv5.py) → writes pinst_pp.zip + class_inst.json
  2. Scoring   (eval_benchmark_val.py --model hovernext) → writes JSON

Designed to be re-run after training finishes: the prediction script skips
already-completed patches, and eval just recomputes AP from whatever masks exist.

    python src/he/code/score_hovernext_cv5.py --gpu-uuid GPU-a952... --folds 0,1,2
    python src/he/code/score_hovernext_cv5.py --gpu-uuid GPU-4f68... --folds 3,4
"""

import argparse
import json
import subprocess
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_TRAIN = os.environ.get("HOVERNEXT_PYTHON", sys.executable)
PY_EVAL = sys.executable
PREDICTOR = ROOT / "code" / "predict_hovernext_cv5.py"
EVAL = ROOT / "code" / "eval_benchmark_val.py"
PRED_BASE = ROOT / "result"
OUT = ROOT / "result"

EVAL_COMMON = ["--window", "whole", "--patch-set", "full",
               "--flow-dir", str(ROOT / "data/nucseg_typed/flows"),
               "--img-dir", str(ROOT / "data/raw/nucseg_tifs/train"),
               "--holdout-file", str(ROOT / "data/nucseg_typed/cv5_folds.csv"),
               "--class-names", str(ROOT / "data/nucseg_typed/flows/summary.json")]


def run_fold(fold, gpu_uuid):
    """Inference + scoring for one fold."""
    pred_root = PRED_BASE / f"next_pred_cv5_large_f{fold}"
    js = OUT / f"benchmark_val_hovernext_cv5_large_f{fold}.json"

    # Phase 1: prediction
    print(f"[next] fold {fold}: predicting → {pred_root}", flush=True)
    rc = subprocess.call(
        [PY_TRAIN, "-u", str(PREDICTOR), "--fold", str(fold),
         "--pred-root", str(pred_root)],
        env={"CUDA_VISIBLE_DEVICES": gpu_uuid,
             "HOME": str(Path.home()),
             "PATH": "/usr/local/bin:/usr/bin:/bin",
             "MPLCONFIGDIR": str(ROOT / ".tmp" / "mpl")})
    if rc:
        print(f"[next] fold {fold}: prediction FAILED rc={rc}", flush=True)
        return None

    # Phase 2: scoring (CPU-bound, no GPU needed)
    print(f"[next] fold {fold}: scoring → {js}", flush=True)
    rc = subprocess.call(
        [PY_EVAL, "-u", str(EVAL), "--model", "hovernext",
         "--pred-root", str(pred_root), "--fold", str(fold),
         "--out", str(js)] + EVAL_COMMON,
        env={"CUDA_VISIBLE_DEVICES": "",
             "HOME": str(Path.home()),
             "PATH": "/usr/local/bin:/usr/bin:/bin",
             "MPLCONFIGDIR": str(ROOT / ".tmp" / "mpl")})
    if rc:
        print(f"[next] fold {fold}: scoring FAILED rc={rc}", flush=True)
        return None

    rec = json.loads(js.read_text())
    result = {k: rec[k] for k in ("ap_macro", "ap_per_class",
                                  "n_patches_used", "n_patches_failed", "seconds")
              if k in rec}
    print(f"[next] fold {fold}: ap_macro={rec['ap_macro']:.4f}  "
          f"used={rec['n_patches_used']}  failed={rec['n_patches_failed']}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu-uuid", required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for fold in [int(x) for x in args.folds.split(",") if x != ""]:
        result = run_fold(fold, args.gpu_uuid)
        if result:
            summary[f"fold{fold}"] = result
        else:
            summary[f"fold{fold}"] = "FAILED"

    # Merge into a combined summary if multiple runs are happening
    combined = OUT / "benchmark_val_hovernext_cv5_large_summary.json"
    existing = {}
    if combined.exists():
        existing = json.loads(combined.read_text())
    existing.update(summary)
    combined.write_text(json.dumps(existing, indent=2))
    print(f"[next] lane done: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
