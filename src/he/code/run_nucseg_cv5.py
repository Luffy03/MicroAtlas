"""Fine-tune our arm on NucSeg, one GPU per lane, folds sequential inside a lane.

This is the NucSeg counterpart of run_pannuke_cv5.py: the same typed-flow trainer,
the same patient-level 5-fold split (--holdout-file), the same 2 % validation slice
and seed 42. What differs is the recipe, which follows the HoVer-Net literature
rather than our PanNuke runs so that the two HoVer arms can be trained with the
identical settings later:

  batch 4, lr 1e-4 with 10 % linear warmup + cosine decay, weight decay 1e-4,
  50 epochs, full-network fine-tune from the published microatlas checkpoint
  (`--pretrained microatlas`; the typed class head is re-initialised).

batch 4 is not a downgrade: it is the value every PanNuke arm used, and it is what
a 24 GB card holds (17 GiB measured). The A800s stay untouched.

`--save-each` keeps a checkpoint every 5 epochs, because the per-epoch validation
loss is only useful if the weights behind its minimum are still on disk to score.
That is ~13 GB per fold, so the tree is dedicated (`src/he/data/nucseg_cv5/`) and folds
whose final checkpoint exists are skipped -- an interrupted lane resumes where it
stopped, and `--name-prefix` separates runs you want to keep side by side.

    python src/he/code/run_nucseg_cv5.py --gpu-uuid GPU-xxxx --folds 0 3 &
    python src/he/code/run_nucseg_cv5.py --gpu-uuid GPU-yyyy --folds 1 4 &
    python src/he/code/run_nucseg_cv5.py --gpu-uuid GPU-zzz --folds 2   &

Each fold ends by running the full held-out fold through evaluate(), which writes
`<name>_ap.npy` / `<name>_masks.npz` labelled with the NucSeg class names taken
from the converter's own summary.json.
"""
import argparse
import os
import subprocess
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "code" / "train_pannuke_typed.py"
PY = sys.executable
FLOW_DIR = ROOT / "data" / "nucseg_typed" / "flows"
SUMMARY_JSON = FLOW_DIR / "summary.json"
IMG_DIR = ROOT / "data" / "raw" / "nucseg_tifs" / "train"
FOLDS_CSV = ROOT / "data" / "nucseg_typed" / "cv5_folds.csv"
OUT_ROOT = ROOT / "data" / "nucseg_cv5"
LOG_DIR = ROOT / "result"


def stamp():
    return time.strftime("%m-%d %H:%M:%S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-uuid", required=True, help="GPU UUID pinned to this lane")
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--pretrained", default="microatlas")
    ap.add_argument("--name-prefix", default="nuc50_",
                    help="checkpoint/file name prefix; change it to keep separate "
                         "runs from skipping each other")
    ap.add_argument("--n-epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--learning-rate", default="1e-4")
    ap.add_argument("--weight-decay", default="1e-4")
    ap.add_argument("--lr-schedule", default="warmup_cosine",
                    choices=["constant", "warmup_cosine"])
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    args = ap.parse_args()

    for p, what in ((FLOW_DIR, "typed NucSeg flows"), (IMG_DIR, "NucSeg images"),
                    (FOLDS_CSV, "fold split"), (SUMMARY_JSON, "class name json")):
        if not p.exists():
            raise SystemExit(f"missing {what}: {p}")

    out_root = Path(args.out_root)
    (out_root / "models").mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)

    def say(msg):
        print(f"[{stamp()}] {msg}", flush=True)

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu_uuid, PYTHONUNBUFFERED="1")
    say(f"gpu={args.gpu_uuid} folds={args.folds} epochs={args.n_epochs} "
        f"batch={args.batch_size} lr={args.learning_rate} wd={args.weight_decay} "
        f"schedule={args.lr_schedule} pretrained={args.pretrained} "
        f"prefix={args.name_prefix} out={out_root}")

    for k in args.folds:
        model_name = f"{args.name_prefix}{Path(args.pretrained).name}_f{k}"
        target = out_root / "models" / model_name
        if target.exists():
            say(f"fold {k}: {target.name} already exists, skipping")
            continue
        cmd = [PY, "-u", str(TRAINER),
               "--flow-dir", str(FLOW_DIR),
               "--img-dir", str(IMG_DIR),
               "--class-names", str(SUMMARY_JSON),
               "--pretrained", args.pretrained,
               "--save-path", str(out_root),
               "--model-name", model_name,
               "--n-epochs", str(args.n_epochs),
               "--batch-size", str(args.batch_size),
               "--learning-rate", args.learning_rate,
               "--weight-decay", args.weight_decay,
               "--lr-schedule", args.lr_schedule,
               "--class-weight-mode", "inv",
               "--val-frac", "0.02",
               "--save-every", str(args.save_every),
               "--save-each",
               "--val-every", "1",
               "--seed", "42",
               "--holdout-file", str(FOLDS_CSV),
               "--holdout-fold", str(k),
               "--gpu", "0"]
        log_path = LOG_DIR / f"{model_name}.log"
        say(f"fold {k}: start -> {log_path.name}")
        t0 = time.time()
        with open(log_path, "w") as log:
            rc = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        hours = (time.time() - t0) / 3600
        if rc == 0 and target.exists():
            say(f"fold {k}: done rc=0 in {hours:.2f} h -> {target}")
        else:
            say(f"fold {k}: FAILED rc={rc} after {hours:.2f} h, see {log_path.name}")
            return 1

    say("all folds in this lane finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
