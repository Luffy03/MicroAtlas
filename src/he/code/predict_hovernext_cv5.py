"""Run Hover-NeXt inference on CV5 holdout patches and write predictions.

Produces the per-patch directory layout that eval_benchmark_val.py --model
hovernext expects:

    pred_root/<stem>/pinst_pp.zip      instance mask (256x256 int32, zarr)
    pred_root/<stem>/class_inst.json   {"<inst_id>": [class_id, cx, cy], ...}

Each fold's best_model checkpoint is used; once training is done the final
best_model contains the 50-epoch winner.

    python src/he/code/predict_hovernext_cv5.py --fold 0 --gpu-uuid GPU-a952...
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "external" / "hover_next_train"
EXTERNAL = ROOT / "external"
DATA = ROOT / "data"
IMG_DIR = DATA / "raw" / "nucseg_tifs" / "train"
HOLDOUT = DATA / "nucseg_typed" / "cv5_folds.csv"
CKPT_BASE = DATA / "next_nucseg_cv5_large"


def make_instance_segmentation(prediction, fg_thresh=0.7, seed_thresh=0.3):
    """Watershed on (fg_prob, hover_x, hover_y) → instance label map."""
    import cv2
    from skimage.segmentation import watershed

    fg = (1.0 - prediction[0, ...]) > fg_thresh
    ws_surface = 1.0 - prediction[1, ...]
    seeds = (prediction[1, ...] > seed_thresh).astype(np.uint8)
    _, markers = cv2.connectedComponents(seeds, connectivity=8)
    labelling = watershed(ws_surface, markers, mask=fg)
    return labelling


def make_ct(pred_class, instance_map):
    """Per-instance class by summing pixel probs then argmax.
    pred_class: (NCLASSES, H, W) raw logits
    instance_map: (H, W) instance IDs
    """
    import torch

    pred_ct = torch.zeros_like(instance_map)
    pred_class_tmp = pred_class.softmax(0)  # softmax over NCLASSES dim
    for instance in instance_map.unique():
        if instance == 0:
            continue
        ct = pred_class_tmp[:, instance_map == instance].sum(1)
        pred_ct[instance_map == instance] = ct.argmax()
    return pred_ct


def post_process(out, NCLASSES=6):
    """
    out: (11, 256, 256) raw model output (numpy float), channels 0-4 inst, 5-10 class.
    Returns: inst_map (H,W) int32, class_map (H,W) int32
    """
    import torch
    from scipy.special import softmax

    pred_inst = out[:5]     # (5, H, W)
    pred_class = out[5:]    # (NCLASSES, H, W)

    # Instance segmentation: channels 2,3,4 = fg_prob, hover_x, hover_y
    pred_3c_raw = pred_inst[2:]  # (3, H, W)
    pred_3c = softmax(pred_3c_raw, axis=0)  # softmax over 3 channels
    inst_map = make_instance_segmentation(pred_3c)
    inst_map = inst_map.astype(np.int32)

    # Per-instance class
    class_t = torch.from_numpy(pred_class)  # (NCLASSES, H, W)
    ct_map = make_ct(class_t, torch.from_numpy(inst_map)).numpy().astype(np.int32)

    return inst_map, ct_map


def get_holdout_stems(fold):
    stems = []
    with open(HOLDOUT) as f:
        for row in csv.DictReader(f):
            if int(row["fold"]) == fold:
                stems.append(row["stem"])
    return stems


def build_model(ckpt_path, device):
    """Load the Hover-NeXt large model from a training checkpoint."""
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(EXTERNAL))
    import torch
    from src.multi_head_unet import get_model as vendor_get_model

    state = torch.load(str(ckpt_path), map_location="cpu")
    enc = "convnextv2_large.fcmae_ft_in22k_in1k"
    model = vendor_get_model(enc=enc, out_channels_cls=6, out_channels_inst=5,
                             pretrained=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval().to(device)
    print(f">>> loaded {ckpt_path} (step {state.get('step', '?')})", flush=True)
    return model


def run_fold(fold, pred_root, device_str):
    """Inference on all holdout patches for a given fold."""
    import torch
    import tifffile
    import zarr
    from scipy.ndimage import center_of_mass

    ckpt = CKPT_BASE / f"fold{fold}" / "train" / "best_model"
    if not ckpt.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt}")

    stems = get_holdout_stems(fold)
    print(f">>> fold {fold}: {len(stems)} holdout patches → {pred_root}", flush=True)

    device = torch.device(device_str)
    model = build_model(ckpt, device)

    pred_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for idx, stem in enumerate(stems):
        outdir = pred_root / stem
        if (outdir / "pinst_pp.zip").exists():
            continue  # already done

        img_path = IMG_DIR / f"{stem}.tif"
        img = tifffile.imread(str(img_path)).astype(np.float32) / 255.0
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        # HWC -> CHW -> 1CHW
        x = torch.from_numpy(img.transpose(2, 0, 1))[None].to(device)

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model(x).squeeze(0).float().cpu().numpy()  # (11, 256, 256)

        inst_map, ct_map = post_process(out)

        # Build class_inst.json: for each unique instance, record class + centroid
        meta = {}
        for inst_id in np.unique(inst_map):
            if inst_id == 0:
                continue
            mask = inst_map == inst_id
            cy, cx = center_of_mass(mask)
            cls = int(ct_map[mask][0])  # first pixel's class (uniform per instance)
            meta[str(int(inst_id))] = [cls, float(cx), float(cy)]

        # Save
        outdir.mkdir(parents=True, exist_ok=True)
        store = zarr.ZipStore(str(outdir / "pinst_pp.zip"), mode="w")
        zarr_group = zarr.group(store=store)
        zarr_group["0"] = inst_map  # index 0: instance mask
        store.close()
        (outdir / "class_inst.json").write_text(json.dumps(meta))

        if (idx + 1) % 20 == 0 or idx == len(stems) - 1:
            print(f"  {idx+1}/{len(stems)}  {time.time()-t0:.0f}s", flush=True)

    elapsed = time.time() - t0
    print(f">>> fold {fold} done: {len(stems)} patches in {elapsed:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, required=True, help="CV5 fold 0-4")
    ap.add_argument("--gpu-uuid", default="", help="CUDA device UUID")
    ap.add_argument("--pred-root", default="",
                    help="override output directory (default: HE/result/next_pred_f{fold})")
    args = ap.parse_args()

    if args.gpu_uuid:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid

    pred_root = Path(args.pred_root) if args.pred_root else (
        ROOT / "result" / f"next_pred_f{args.fold}")

    run_fold(args.fold, pred_root, "cuda:0")


if __name__ == "__main__":
    main()
