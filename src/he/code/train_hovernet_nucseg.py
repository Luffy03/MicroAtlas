"""Train the official HoVer-Net code path on the NucSeg five folds.

Everything HoVer-Net-specific lives here instead of inside `hover_net/` so the
vendored repo stays a clean checkout of upstream.  We hand `run_train.py`'s
TrainManager a one-phase config built to the shared recipe agreed for all arms
(D3): fine-tune the released PanNuke weights, batch 4, AdamW lr 1e-4 /
wd 1e-4, 10% linear warmup then cosine to zero, 50 epochs, seed 42, and the
same fold split as our own model -- which `convert_nucseg_to_hover.py` already
materialised as symlink directories of .npy patches.

What is deliberately NOT unified is the objective: np/hv/tp losses and their
weights are HoVer-Net's own, the way the authors published them.

    # one fold, one card
    python src/he/code/train_hovernet_nucseg.py --fold 0 --gpu-uuid <UUID>

    # quick sanity run on a handful of patches before spending a night
    python src/he/code/train_hovernet_nucseg.py --fold 0 --gpu-uuid <UUID> --smoke 48
"""

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

# imgaug 0.4.0, the version this repo pins, still writes `np.bool` for the
# builtin, which numpy >=1.24 dropped.  Aliasing it back is what the numpy
# deprecation note itself recommends and changes no behaviour.
if not hasattr(np, "bool"):
    np.bool = bool

ROOT = Path(__file__).resolve().parents[1]
HOVER_REPO = ROOT / "external" / "hover_net"
DEFAULT_DATA = ROOT / "data" / "hover_nucseg"
DEFAULT_TAR = HOVER_REPO / "pretrained" / "hovernet_fast_pannuke_type_tf2pytorch.tar"
DEFAULT_SAVE = ROOT / "data" / "hover_nucseg_cv5"

NR_TYPE = 6            # background + granulocyte/lymphocyte/plasma/stromal/tumor
ACT_SHAPE = [256, 256]  # `fast` mode input
OUT_SHAPE = [164, 164]  # `fast` mode output


def warmup_cosine(n_epochs, warmup_frac=0.1):
    """Per-epoch LR multiplier: linear ramp, then cosine down to ~0."""
    n_warm = max(1, int(round(warmup_frac * n_epochs)))

    def fn(epoch):
        if epoch < n_warm:
            return 0.05 + 0.95 * (epoch + 1) / n_warm
        prog = (epoch - n_warm) / max(1, n_epochs - n_warm)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    return fn


def valid_scalars(raw_data, nr_types):
    """The numbers of `proc_valid_step_output`, without its picture panel.

    The repo builds that panel by taking `np.min` over a list of unequal-length
    shape tuples, which numpy >=1.24 rejects; the scalars themselves are
    unaffected, so they are recomputed here and nothing is dropped from the log.
    """
    import numpy as np

    def stack(key):
        value = raw_data[key]
        # AccumulateRawOutput hands back one array per step, not a batch
        return value if isinstance(value, np.ndarray) else np.concatenate(list(value))

    prob_np = stack("prob_np")
    true_np = stack("true_np")
    pred_np = np.array(prob_np > 0.5, dtype=np.int32)
    t = np.array(true_np == 1, np.int32)
    p = np.array(pred_np == 1, np.int32)
    nr_pixels = true_np.size
    track = {
        "np_acc": float((pred_np == true_np).mean()),
        "np_dice": float(2 * (p * t).sum() / ((p + t).sum() + 1.0e-8)),
    }

    if nr_types is not None:
        pred_tp, true_tp = stack("pred_tp"), stack("true_tp")
        for type_id in range(nr_types):
            tt = np.array(true_tp == type_id, np.int32)
            pp = np.array(pred_tp == type_id, np.int32)
            track["tp_dice_%d" % type_id] = \
                float(2 * (pp * tt).sum() / ((pp + tt).sum() + 1.0e-8))

    diff = stack("pred_hv") - stack("true_hv")
    track["hv_mse"] = float((diff * diff).sum() / nr_pixels)
    return {"scalar": track, "image": {}}


def build_config(args):
    import torch.optim as optim
    from models.hovernet.net_desc import create_model
    from models.hovernet.targets import gen_targets, prep_sample
    from models.hovernet import opt as hover_opt
    from run_utils.callbacks.base import (PeriodicSaver, VisualizeOutput,
                                          ProcessAccumulatedRawOutput)
    from run_utils import engine as engine_mod

    if not args.pretrained.exists():
        raise SystemExit(f"released PanNuke weights missing: {args.pretrained}")

    # keep the authors' loss terms and the validation bookkeeping, only replace
    # the saver cadence so 50 epochs do not eat 50 checkpoints, and swap out the
    # two callbacks that route through the shape-breaking visualiser
    engine_opt = hover_opt.get_config(NR_TYPE, "fast")["run_engine"]
    for runner in ("train", "valid"):
        engine_opt[runner]["nr_procs"] = args.nr_procs if runner == "train" else 4
    cbs = engine_opt["train"]["callbacks"][engine_mod.Events.EPOCH_COMPLETED]
    cbs = [PeriodicSaver(per_n_epoch=args.save_every) if isinstance(cb, PeriodicSaver)
           else cb for cb in cbs if not isinstance(cb, VisualizeOutput)]
    if not any(isinstance(cb, PeriodicSaver) for cb in cbs):
        raise SystemExit("could not find PeriodicSaver to retune")
    engine_opt["train"]["callbacks"][engine_mod.Events.EPOCH_COMPLETED] = cbs
    vcbs = engine_opt["valid"]["callbacks"][engine_mod.Events.EPOCH_COMPLETED]
    vcbs = [ProcessAccumulatedRawOutput(lambda a: valid_scalars(a, NR_TYPE))
            if isinstance(cb, ProcessAccumulatedRawOutput) else cb for cb in vcbs]
    engine_opt["valid"]["callbacks"][engine_mod.Events.EPOCH_COMPLETED] = vcbs

    lr_lambda = warmup_cosine(args.n_epochs)
    phase = {
        "run_info": {
            "net": {
                "desc": lambda: create_model(input_ch=3, nr_types=NR_TYPE,
                                             freeze=False, mode="fast"),
                "optimizer": [optim.AdamW, {"lr": args.learning_rate,
                                            "betas": (0.9, 0.999),
                                            "weight_decay": args.weight_decay}],
                "lr_scheduler": lambda x: optim.lr_scheduler.LambdaLR(x, lr_lambda),
                "extra_info": {"loss": {
                    "np": {"bce": 1, "dice": 1},
                    "hv": {"mse": 1, "msge": 1},
                    "tp": {"bce": 1, "dice": 1},
                }},
                "pretrained": str(args.pretrained),
            },
        },
        "target_info": {"gen": (gen_targets, {}), "viz": (prep_sample, {})},
        "batch_size": {"train": args.batch_size, "valid": args.batch_size * 2},
        "nr_epochs": args.n_epochs,
    }
    return {"phase_list": [phase], "run_engine": engine_opt}


def symlink_dir(src_dir, dst_dir, names):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in dst_dir.glob("*.npy"):
        p.unlink()
    for name in names:
        src = Path(src_dir) / name
        if not src.exists():
            raise SystemExit(f"{src} missing -- run convert_nucseg_to_hover.py first")
        (dst_dir / name).symlink_to(src)
    return dst_dir


def data_dirs(args, fold):
    """Resolve train/valid patch directories for this fold."""
    fold_dir = Path(args.data) / f"fold{fold}"
    train_dir, valid_dir = fold_dir / "train", fold_dir / "valid"
    if not train_dir.is_dir() or not valid_dir.is_dir():
        raise SystemExit(f"{train_dir} not built; run convert_nucseg_to_hover.py")
    if args.smoke:
        train = sorted(p.name for p in train_dir.glob("*.npy"))[:args.smoke]
        valid = sorted(p.name for p in valid_dir.glob("*.npy"))[:max(4, args.smoke // 8)]
        # scratch lives beside the real logs but never inside a fold's log dir,
        # which run_once() wipes before it starts
        base = Path(args.save_root).parent / "_smoke" / f"fold{fold}"
        train_dir = symlink_dir(fold_dir / "train", base / "train", train)
        valid_dir = symlink_dir(fold_dir / "valid", base / "valid", valid)
        args.save_root = str(base / "logs")
    return str(train_dir), str(valid_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--gpu-uuid", required=True,
                    help="CUDA device UUID; must be set before torch loads")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--pretrained", default=str(DEFAULT_TAR), type=Path)
    ap.add_argument("--save-root", default=str(DEFAULT_SAVE))
    ap.add_argument("--n-epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--nr-procs", type=int, default=16, help="dataloader workers")
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--smoke", type=int, default=0,
                    help="train on only this many patches, in a scratch directory")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    sys.path.insert(0, str(HOVER_REPO))   # the vendored repo is not installed
    args.save_root = str(Path(args.save_root) / f"fold{args.fold}")
    train_dir, valid_dir = data_dirs(args, args.fold)

    import torch  # noqa: E402  (after CUDA_VISIBLE_DEVICES is pinned)
    from run_train import TrainManager  # noqa: E402

    print(f">>> hovernet fold {args.fold}: {train_dir} / {valid_dir}")
    print(f">>> device {args.gpu_uuid}, torch {torch.__version__}, "
          f"visible cuda {torch.cuda.device_count()}")
    print(f">>> AdamW lr={args.learning_rate} wd={args.weight_decay} "
          f"batch={args.batch_size} epochs={args.n_epochs} warmup+cosine "
          f"seed={args.seed} start={args.pretrained.name}")

    trainer = TrainManager()
    trainer.model_config = build_config(args)
    trainer.train_dir_list = [train_dir]
    trainer.valid_dir_list = [valid_dir]
    trainer.log_dir = args.save_root + "/"
    trainer.shape_info = {
        "train": {"input_shape": ACT_SHAPE, "mask_shape": OUT_SHAPE},
        "valid": {"input_shape": ACT_SHAPE, "mask_shape": OUT_SHAPE},
    }
    trainer.type_classification = True
    trainer.seed = args.seed
    trainer.logging = True
    trainer.debug = args.nr_procs == 0
    trainer.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
