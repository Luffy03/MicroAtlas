"""Score the five HoVer-Net folds on their hold-out patches, on the free 3090s.

The five trainings are done (`fold{k}/net_epoch=50.tar`), so the two cards they
were fighting over are idle; this spends them on the AP numbers.  Each fold's
model is scored on exactly the patches that fold never trained on, which is the
`--patch-set full --holdout-file ... --fold k` path of eval_benchmark_val.py.

    python src/he/code/score_hovernet_cv5.py --gpu-uuid GPU-4f68... --folds 0,1,2 &
    python src/he/code/score_hovernet_cv5.py --gpu-uuid GPU-f082... --folds 3,4 &
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
EVAL = ROOT / "code" / "eval_benchmark_val.py"
CKPTS = ROOT / "data" / "hover_nucseg_cv5"
OUT = ROOT / "result"

COMMON = ["--window", "whole", "--patch-set", "full",
          "--flow-dir", str(ROOT / "data" / "nucseg_typed" / "flows"),
          "--img-dir", str(ROOT / "data" / "raw" / "nucseg_tifs" / "train"),
          "--holdout-file", str(ROOT / "data" / "nucseg_typed" / "cv5_folds.csv"),
          "--class-names", str(ROOT / "data" / "nucseg_typed" / "flows" / "summary.json")]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu-uuid", required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for fold in [int(x) for x in args.folds.split(",") if x != ""]:
        weights = CKPTS / f"fold{fold}" / "net_epoch=50.tar"
        if not weights.exists():
            print(f"[score] fold {fold}: no {weights}, skipping", flush=True)
            continue
        js = OUT / f"benchmark_val_hovernet_cv5_f{fold}.json"
        cmd = [PY, "-u", str(EVAL), "--model", "hovernet", "--weights", str(weights),
               "--fold", str(fold), "--gpu", "0", "--out", str(js)] + COMMON
        print(f"[score] fold {fold} on {args.gpu_uuid[:8]} -> {js}", flush=True)
        rc = subprocess.call(cmd, env={"CUDA_VISIBLE_DEVICES": args.gpu_uuid,
                                       "HOME": str(Path.home()),
                                       "PATH": "/usr/bin:/bin",
                                       "MPLCONFIGDIR": str(ROOT / ".tmp" / "mpl")})
        if rc:
            raise SystemExit(f"fold {fold} scoring failed (rc={rc})")
        rec = json.loads(js.read_text())
        summary[f"fold{fold}"] = {k: rec[k] for k in ("ap_macro", "ap_per_class",
                                                       "n_patches_used", "seconds")
                                  if k in rec}
        print(f"[score] fold {fold}: ap_macro={rec.get('ap_macro', 'NA'):.4f}  "
              f"n={rec.get('n_patches_used', 0)}  "
              f"{rec.get('seconds', 0):.1f}s", flush=True)

    print(f"[score] done: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
