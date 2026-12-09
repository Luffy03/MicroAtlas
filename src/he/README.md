# H&E nuclear profiling

This guide covers the NucSeg benchmark and TCGA histology analysis in Figure 5. Commands below start from the repository root. The core scripts were developed with Cellpose 4.0.8. Install a PyTorch build for your CUDA version and the [OpenSlide system library](https://openslide.org/download/) before running whole-slide inference.

```sh
python -m pip install 'cellpose==4.0.8' scipy pandas tifffile fastremap tqdm opencv-python-headless openslide-python
```

## NucSeg five-fold benchmark

Obtain the NucSeg original-format data via [Histo-Miner](https://doi.org/10.1371/journal.pcbi.1013907). Extract `NucSeg_OriginalFormat` under `src/he/data/nucseg/raw/`. The [fixed fold assignment](data/nucseg_typed/cv5_folds.csv) contains 1,706 patches. The conversion writes RGB patches, typed flows and a class map to the locations expected by the benchmark.

```sh
python src/he/code/prepare_nucseg_typed.py
python src/he/code/run_nucseg_cv5.py --gpu-uuid "$GPU_UUID" --pretrained /path/to/microatlas --name-prefix microatlas_
python src/he/code/run_nucseg_cv5.py --gpu-uuid "$GPU_UUID" --pretrained cpsam --name-prefix cpsam_
```

Set `GPU_UUID` using `nvidia-smi -L`. The archived MicroAtlas fold runs used 50 epochs, batch size 4, learning rate 1e-4 with warmup and cosine decay, and weight decay 1e-4. The schedule and weight decay match the checked-in runner defaults. The current manuscript describes a different schedule and weight decay.

Score the resulting MicroAtlas and Cellpose-SAM checkpoints with `eval_benchmark_val.py --model ours --weights /path/to/fold_checkpoint --fold 0` and supply `--flow-dir src/he/data/nucseg_typed/flows --img-dir src/he/data/raw/nucseg_tifs/train --holdout-file src/he/data/nucseg_typed/cv5_folds.csv --class-names src/he/data/nucseg_typed/flows/summary.json`. Repeat for folds 0 through 4.

For HoVer-Net and HoVer-NeXt, place the upstream working copies in `src/he/external/hover_net` and `src/he/external/hover_next_train` and install their respective dependencies. Use [HoVer-Net](https://github.com/vqdang/hover_net) and the [HoVer-NeXt release](https://doi.org/10.5281/zenodo.10635618) for the PanNuke initialization. The converters are `convert_nucseg_to_hover.py` and `convert_nucseg_to_next.py`. For each fold, use `train_hovernet_nucseg.py` or `train_hovernext_nucseg.py` with the selected initialization via `--pretrained`. Run `score_hovernet_cv5.py` and `score_hovernext_cv5.py` to get per-fold AP at IoU 0.5. Set `HOVERNEXT_PYTHON` if HoVer-NeXt uses a separate environment. These wrappers expect a HoVer-NeXt training checkout with the matching training API.

## PanNuke and TCGA whole-slide inference

Use the [official PanNuke folds](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/) and [MicroAtlas-2B](https://huggingface.co/datasets/MicroAtlas/MicroAtlas-2B). The PanNuke preparation scripts document the original mask array paths and the paired image/flow layout. Run `prepare_typed_labels.py` followed by `prepare_pannuke_typed_flows.py` to make five-class targets. The nine-output trainer is `train_pannuke_typed.py`. Its initialization is the base [MicroAtlas checkpoint](https://huggingface.co/MicroAtlas/microatlas-model).

For analysis of the archived cohort, use the PanNuke-typed checkpoint `microatlas_he_pannuke5` at `src/he/data/pannuke_he/models/microatlas_he_pannuke5`. The exact typed checkpoint is required to reproduce the archived segmentation; inference does not use the base segmentation checkpoint. The typed checkpoint is not bundled with this GitHub release.

Obtain the diagnostic H&E slides from [GDC](https://portal.gdc.cancer.gov/) using the included [TCGA case list](reference/tcga_cases.csv), which contains 422 COAD, 353 STAD and 259 CESC cases. The case list records patients rather than GDC slide UUIDs. Use `build_slide_manifest.py` to inspect local slides. For each selected slide, run the following, replacing the cohort and case placeholders with actual values.

```sh
python src/he/code/infer_tcga_wsi.py --slide /path/to/slide.svs \
  --out-dir src/he/result/tcga_full/COHORT_CASE --dtype bf16 --nuc-train-px 19.2
python src/he/code/build_tissue_manifest.py --cohorts COAD,STAD,CESC
```

The tissue manifest contains the five nuclear counts and fractions for each completed slide. Use the selected diagnostic slide per patient when preparing the cohort input.

## RNA immune-program concordance

Prepare one row per patient in each input. The fractions CSV needs `patient_id` and `f_Inflammatory`. The pan-cancer expression CSV uses patient IDs in its first column and gene symbols as columns, with values on the log2(TPM+1) scale. The MCP-counter CSV uses patient IDs in the first column and the named immune populations as columns. The script z-scores each gene within a cohort before averaging the available genes in each signature. The MCP immune score is the mean across the seven specified MCP-counter populations.

```sh
python src/he/code/immune_concordance.py --fractions /path/to/fractions.csv \
  --expression /path/to/TCGA_transcriptomics.csv --mcp /path/to/mcp_scores.csv \
  --out immune_concordance.csv
```

The [reference correlation table](reference/immune_concordance.csv) was recomputed from the archived cohort score tables and contains the 15 Figure 5e correlations.
