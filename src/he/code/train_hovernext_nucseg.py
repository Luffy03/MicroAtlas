"""Train Hover-NeXt on the NucSeg folds with the authors' own training loop.

The vendored `hover_next_train/train.py` cannot simply be pointed at our data:
it takes every knob from a .toml, but the file names, the fold logic and the
output directory are hardwired to PanNuke's three folds, and its `__main__`
derives the experiment directory from `experiment + "_" + fold`.  This wrapper
keeps their loop untouched and drives `supervised_training()` directly, the
same way train_hovernet_nucseg.py drives HoVer-Net's TrainManager.

What gets unified with the other two arms (decision D3): start from the authors'
released PanNuke checkpoint, batch 4, AdamW lr 1e-4 / wd 1e-4, 50 epochs over
the same five-fold split.  Two translations are unavoidable because their code
counts steps instead of epochs:

  * `training_steps`   = epochs * ceil(n_train / batch) -- the same number of
    weight updates our arms do, and `validation_step` is set to one epoch so a
    checkpoint is scored once per epoch like everywhere else;
  * `warmup_steps`     = the first 10% of training, which in this repo means
    "encoder frozen", not "learning rate ramped" -- their own definition of
    warmup, kept as published.

Three things in their data path force how this must be launched, and each is
commented where it bites: a DistributedSampler needs a process group (so this
runs under torchrun), the DataLoader passes prefetch_factor (so num_workers
must be > 0), and validation drops any incomplete batch (so the validation
batch has to fit inside a 23-31 patch split).

Usage -- one fold, one card:

    CUDA_VISIBLE_DEVICES=<uuid> torchrun --standalone --nnodes=1 --nproc-per-node=1 \
        src/he/code/train_hovernext_nucseg.py --fold 0

    # quick timing probe: 40 steps, scratch output directory
    ... --fold 0 --smoke-steps 40
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEXT_REPO = ROOT / "external" / "hover_next_train"
# their validation metric imports pannuke_metrics_master.utils, which the authors
# deliberately did not vendor (no license in the upstream repo).  It lives here
# instead, and because the folder in the repo has no __init__.py both directories
# merge into one namespace package -- the vendored repo stays a clean checkout.
EXTERNAL = ROOT / "external"
DATA = ROOT / "data" / "next_nucseg"
SAVE = ROOT / "data" / "next_nucseg_cv5"
# the authors' published checkpoints (Zenodo 10635618), both already on disk.
# PanNuke was only ever released for the tiny backbone -- the record carries
# pannuke_convnextv2_tiny_1/2/3 plus lizard_convnextv2_{tiny,base,large} -- so
# a large arm has to take its backbone from the Lizard model, which is the
# same convnextv2_large architecture trained on a different nuclei dataset.
# "whole" loads every tensor, "encoder" keeps only the backbone; see warm_start.
BACKBONES = {
    "tiny": dict(
        encoder="convnextv2_tiny.fcmae_ft_in22k_in1k",
        checkpoint=(ROOT / "data" / "weights"
                        "/pannuke_convnextv2_tiny_1/train/best_model"),
        seed_mode="whole", save=SAVE),
    "large": dict(
        encoder="convnextv2_large.fcmae_ft_in22k_in1k",
        checkpoint=(ROOT / "data" / "weights"
                        "/lizard_convnextv2_large/train/best_model"),
        seed_mode="encoder", save=Path(str(SAVE) + "_large")),
}

NR_CLS = 6              # background + the five NucSeg cell types
INST_CHANNELS = 5       # 2 centre-vector channels + the 3-class map


def warm_start(hover_next, checkpoint, mode="whole", device="cpu"):
    """Replace their model factory with one that also loads the published weights.

    Two seeds, because the two backbones have two different provenances:

      whole   -- convnextv2_tiny: the authors published a PanNuke checkpoint of
                 this exact shape, so every tensor in it is loaded and anything
                 that does not line up ends the run.
      encoder -- convnextv2_large: no PanNuke large checkpoint exists (Zenodo
                 10635618 ships tiny_1/2/3 for PanNuke and tiny/base/large only
                 for Lizard), so the only published large weights we have are
                 the Lizard ones, whose classification head speaks 8 classes.
                 This is exactly the case their own `pretrained = "<path>"`
                 branch was written for: it copies `encoder.*` and leaves the
                 decoders and both heads freshly initialised.

    `load_checkpoint` in the vendored repo is not used by either path: it
    insists on a `step` key and restores the optimizer with it, because it was
    written for the authors' own 200k-step run.  The released files are plain
    `{"model_state_dict": ...}` -- the same tensors without that history.  So
    the weights are handed to the freshly built model here and the training
    loop is told there is no checkpoint to resume; a new fine-tune run starts
    with a new optimiser.  Silent partial loading is the failure mode this
    experiment is most exposed to, so every branch verifies what it swapped.
    """
    import torch

    from src.multi_head_unet import get_model as vendor_get_model

    def get_model(enc, out_channels_cls, out_channels_inst, pretrained=False):
        model = vendor_get_model(enc=enc, out_channels_cls=out_channels_cls,
                                 out_channels_inst=out_channels_inst, pretrained=False)
        state = torch.load(str(checkpoint), map_location=device)["model_state_dict"]
        ours = model.state_dict()

        if mode == "encoder":
            keep = [k for k in state if k.startswith("encoder.")]
            bad = [k for k in keep if k not in ours or state[k].shape != ours[k].shape]
            if bad:
                raise SystemExit(f"{checkpoint} has {len(bad)} encoder tensors that do "
                                 f"not fit {enc} (e.g. {bad[:3]})")
            for k in keep:
                ours[k] = state[k]
            model.load_state_dict(ours)      # strict: the fresh keys must be complete
            fresh = len(state) - len(keep)
            print(f">>> warm start (encoder only) from {checkpoint}: "
                  f"{len(keep)} donor tensors loaded into the {enc} backbone, "
                  f"{fresh} donor tensors (decoders + both heads, built for a "
                  f"different class count) left freshly initialised", flush=True)
        else:
            # strict=False only buys the key lists; a mismatch still ends the run
            result = model.load_state_dict(state, strict=False)
            if result.missing_keys or result.unexpected_keys:
                raise SystemExit(
                    f"{checkpoint} does not fit this model: "
                    f"{len(result.missing_keys)} keys missing "
                    f"(e.g. {result.missing_keys[:3]}), "
                    f"{len(result.unexpected_keys)} unexpected "
                    f"(e.g. {result.unexpected_keys[:3]})")
            print(f">>> warm start from {checkpoint}: "
                  f"{len(state)} tensors loaded, encoder and both heads", flush=True)

        total = sum(p.numel() for p in model.parameters())
        enc_n = sum(p.numel() for p in model.encoder.parameters())
        print(f">>> {enc}: {total / 1e6:.1f} M parameters, {enc_n / 1e6:.1f} M of "
              f"them the backbone", flush=True)
        return model

    hover_next.get_model = get_model


def build_params(fold, args, manifest, backbone):
    """The equivalent of their sample_configs/*.toml, tuned to the shared recipe."""
    entry = manifest["folds"][f"fold{fold}"]
    n_train = args.limit or entry["train"]
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    n_steps = args.smoke_steps or args.n_epochs * steps_per_epoch
    return {
        # ---- data: our converted tree, dressed up as PanNuke fold 1 so that
        # slot 1 = train and slot 2 = valid (see convert_nucseg_to_next.py)
        "dataset": "pannuke",
        "data_path": str(Path(args.data) / f"fold{fold}"),
        "fold": 1,
        "test_as_val": False,
        # ---- model: convnextv2 backbone, seeded from a published checkpoint
        "encoder": backbone["encoder"],
        "out_channels_cls": NR_CLS,
        "inst_channels": INST_CHANNELS,
        "pretrained": False,
        # deliberately empty: their resume path also restores the optimizer and
        # the step counter, which belong to the authors' own 200k-step schedule.
        # The published weights are handed to the freshly built model instead,
        # see warm_start below -- a new fine-tune run starts with a new optimiser.
        "checkpoint_path": "",
        # ---- optimiser: identical to the other arms
        "batch_size": args.batch_size,
        # their validation sampler has drop_last=True, so any batch size that
        # does not divide the 23-31 patch split silently skips the remainder
        # (and one that exceeds it validates on nothing at all); 1 covers every
        # patch in every fold and the forward pass is cheap
        "validation_batch_size": 1,
        "learning_rate": args.learning_rate,
        "min_learning_rate": 1e-7,
        "weight_decay": args.weight_decay,
        "training_steps": n_steps,
        "validation_step": steps_per_epoch,
        "checkpoint_step": steps_per_epoch * args.save_every,
        "warmup_steps": max(1, int(round(0.1 * n_steps))),
        # ---- objective: theirs, unchanged (focal CE + centre-vector/3-channel
        # instance loss at lambda 0.1), because that is the published method
        "fl_gamma": 2.0,
        "loss_lambda": 0.1,
        "label_smoothing": 0.1,
        "use_weighted_sampling": True,
        "use_ema_loss": False,
        "optim_metric": "pannuke",
        "seed": args.seed,
        # ---- augmentation: their PanNuke block, unchanged
        "color_scale": 0.4,
        "aug_params_fast": {
            "mirror": {"prob_x": 0.5, "prob_y": 0.5, "prob": 0.5},
            "translate": {"max_percent": 0.05, "prob": 0.2},
            "scale": {"min": 0.8, "max": 1.2, "prob": 0.2},
            "zoom": {"min": 0.5, "max": 1.5, "prob": 0.2},
            "rotate": {"max_degree": 179, "prob": 0.75},
            "shear": {"max_percent": 0.1, "prob": 0.2},
            "elastic": {"alpha": [120, 120], "sigma": 8, "prob": 0.5},
        },
        "num_workers": args.num_workers,
        "use_amp": not args.no_amp,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--gpu-uuid", default="",
                    help="CUDA device UUID; set as CUDA_VISIBLE_DEVICES before torch "
                         "loads (the lane driver may also set it)")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--backbone", default="tiny", choices=sorted(BACKBONES),
                    help="which published Hover-NeXt to run; it picks the encoder, "
                         "the seed checkpoint and the output directory")
    ap.add_argument("--save-root", default="",
                    help="override the per-backbone output directory")
    ap.add_argument("--pretrained", default="",
                    help="override the donor checkpoint")
    ap.add_argument("--manifest", default=str(Path(DATA) / "manifest.json"))
    ap.add_argument("--n-epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=6,
                    help="dataloader workers; their DataLoader cannot run with 0")
    ap.add_argument("--save-every", type=int, default=10, help="epochs between checkpoints")
    ap.add_argument("--smoke-steps", type=int, default=0,
                    help="stop after this many steps, in a scratch directory")
    ap.add_argument("--limit", type=int, default=0,
                    help="selfcheck-sized runs only: pretend the split is this long")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    backbone = dict(BACKBONES[args.backbone])
    if args.pretrained:
        backbone["checkpoint"] = Path(args.pretrained)
    if args.save_root:
        backbone["save"] = Path(args.save_root)
    if args.gpu_uuid:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    if args.num_workers < 1:
        raise SystemExit("their DataLoader passes prefetch_factor, which torch "
                         "refuses to build with num_workers=0")
    if not backbone["checkpoint"].exists():
        raise SystemExit(f"published checkpoint missing: {backbone['checkpoint']}")

    manifest = json.loads(Path(args.manifest).read_text())
    params = build_params(args.fold, args, manifest, backbone)
    save_root = Path(backbone["save"])
    if args.smoke_steps:
        # scratch inside this backbone's own tree, so a large probe cannot land
        # in the middle of the tiny arm's results
        save_root = save_root / "_smoke" / f"fold{args.fold}"
        log_dir = save_root / "train"
    else:
        log_dir = save_root / f"fold{args.fold}" / "train"
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir.parent / "params.json", "w") as fh:
        json.dump(params, fh, indent=2, default=str)

    for extra in (str(NEXT_REPO), str(EXTERNAL)):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    import torch  # noqa: E402  (after CUDA_VISIBLE_DEVICES is pinned)
    import train as hover_next     # the vendored loop

    # their module sets CUDA_LAUNCH_BLOCKING=1 at import time, which forces a
    # device sync after every kernel and is pure throughput loss on a 3090; it
    # is a leftover debug switch, so drop it again before CUDA is initialised
    blocking = os.environ.pop("CUDA_LAUNCH_BLOCKING", None)

    print(f">>> hovernext {args.backbone} ({params['encoder']}) fold {args.fold}: "
          f"{params['data_path']}")
    print(f">>> {params['training_steps']} steps = {args.n_epochs} epochs x "
          f"{params['validation_step']} steps, batch {params['batch_size']}, "
          f"lr {params['learning_rate']}, wd {params['weight_decay']}, "
          f"encoder frozen for the first {params['warmup_steps']} steps")
    print(f">>> warm start {backbone['seed_mode']} from {backbone['checkpoint']} "
          f"(their own resume path is left empty on purpose)")
    print(f">>> out {log_dir} | torch {torch.__version__}, visible cuda "
          f"{torch.cuda.device_count()}, CUDA_LAUNCH_BLOCKING was {blocking!r}")

    hover_next.log_dir = str(log_dir)          # their __main__ sets this global
    warm_start(hover_next, backbone["checkpoint"], backbone["seed_mode"])
    hover_next.supervised_training(params)
    return 0


if __name__ == "__main__":
    sys.exit(main())
