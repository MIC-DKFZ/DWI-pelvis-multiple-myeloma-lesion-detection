# Focal-lesion detection in multiple myeloma from whole-body DWI

Copyright German Cancer Research Center (DKFZ) and contributors. Please make sure
that your usage of this code is in compliance with [its license](LICENSE).

Study-specific preprocessing, training configurations and evaluation code for the
nnDetection-based detection of myeloma focal lesions (FL) across seven diffusion
input configurations (b=50, b=800, ADC and their combinations).

This repository is a **reproducibility companion** to the paper. It contains the
code and configurations needed to retrace the analysis; it does **not** contain
patient data (see *Data availability* below). The detector itself is
[nnDetection](https://github.com/MIC-DKFZ/nnDetection), which is publicly
available.

## Layout

```
config.py                     # paths + the config/threshold table (edit DWI_PROJECT_ROOT)
preprocessing/
  README.md                   # left-hemipelvis VOI crop/mask, dataset assembly
  crop_mask.py                # crop-to-marrow + mask reference script (NIfTI in/out)
training/
  README.md                   # how the 7 models were trained
  configs/TaskXXX/            # verbatim nnDetection config.yaml / plan.json per model
evaluation/
  detection_core.py           # box handling + IoU matching primitives (shared)
  thresholds.py               # F2-optimal operating-threshold selection (config.TASKS)
  bootstrap.py                # patient-level bootstrap engine -> summary + comparison CSVs
  missed_lesions.py           # sensitivity + % patients with >=1 missed lesion
  size_stratified.py          # sensitivity by lesion size, <=15 vs >15 mm
  iou_sensitivity.py          # sens/prec/F1 at IoU 0.1/0.25/0.5
  froc.py                     # FROC curve + score, 7 FPPI operating points
figures/
  figure3_metric_bars.py            # Figure 3: per-config metric bars (bootstrap CIs)
  figure4_pairwise_heatmaps.py      # Figure 4: pairwise-comparison heatmaps
  figureS1_internal_external_bars.py  # Supp. Fig.: internal vs external performance
  figureS2_froc_curves.py           # Supp. Fig.: FROC curves, seven configurations
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export DWI_PROJECT_ROOT=/path/to/your/experiment/tree   # see config.py for the expected layout
```

## Running the analyses

All evaluation scripts read the consolidated nnDetection predictions and the
reference masks (paths resolved in `config.py`) and print their results:

```bash
# Operating thresholds: reproduce the F2-optimal values in config.TASKS
python -m evaluation.thresholds

# Per-metric tables printed to stdout
python -m evaluation.missed_lesions
python -m evaluation.size_stratified
python -m evaluation.iou_sensitivity
python -m evaluation.froc
```

#### Operating-threshold selection (`evaluation/thresholds.py`)

The per-configuration confidence thresholds in `config.TASKS` are **not** chosen
by hand. For each configuration the threshold is selected on the
cross-validation (held-out fold) predictions as the value that maximises the
**F2-score**, which weights sensitivity above precision and therefore favours
not missing lesions:

```
F2 = 5 · precision · sensitivity / (4 · precision + sensitivity)
```

The selection sweeps every candidate confidence threshold, pools TP/FP/FN over
all validation patients at that threshold, computes F2, and keeps the threshold
with the highest F2. It reads the per-threshold count CSVs nnDetection's
analysis writes under each model's `val_analysis/` directory (see
`config.val_analysis_dir`), so **no re-inference is needed**. These are
held-out *validation* predictions — the test set plays no part in choosing the
thresholds. `python -m evaluation.thresholds` prints, per configuration, the
recomputed threshold next to the value stored in `config.TASKS`; they match
exactly for every configuration whose `val_analysis/` is present in the tree.

The bar charts and heatmaps are driven by the bootstrap engine, which writes a
per-model `bootstrap_summary_<cohort>.csv` and a pairwise
`bootstrap_comparison_<cohort>.csv` for each cohort (`all`, `HD8_intern`,
`extern`). Outputs go to `$DWI_RESULTS_DIR` (default: the current directory), so
a re-run never overwrites the published tables shipped under the model tree:

```bash
export DWI_RESULTS_DIR=./results
python -m evaluation.bootstrap all HD8_intern extern

python figures/figure3_metric_bars.py            results/bootstrap_summary_all.csv
python figures/figure4_pairwise_heatmaps.py      results/bootstrap_comparison_all.csv
python figures/figureS1_internal_external_bars.py \
    results/bootstrap_summary_HD8_intern.csv results/bootstrap_summary_extern.csv
python figures/figureS2_froc_curves.py           # recomputes curves directly
```

> Metric sources: F1, Spearman, CCC and the single-IoU AP (`ap`, used only for
> the pairwise heatmap) are bootstrapped here from the shipped predictions. The
> manuscript's **mAP** (AP averaged over IoU 0.10–0.50) is *not* recomputed — it
> is read straight from nnDetection's own bootstrapped metrics
> (`results_boxes_iqr_boot.json`) and written into the summary CSV, so the mAP
> bar shows nnDetection's authoritative value and CI (Table 2).

### Conventions worth knowing

* nnDetection stores boxes as `[z1, y1, z2, y2, x1, x2]`; the code reorders them
  to `[x1, y1, x2, y2, z1, z2]` (see `evaluation/detection_core.py`).
* A reference lesion counts as detected at **3-D IoU ≥ 0.1**, with reference
  boxes padded by one voxel per side.
* Lesion matching for F1/AP is **greedy 1:1**: predictions are taken in
  descending confidence and each claims the best still-unclaimed lesion, so only
  the single highest-confidence box on a lesion is a true positive and any
  further boxes on it are false positives.
* Threshold-dependent metrics use the **F2-optimal per-model operating
  thresholds** in `config.TASKS`.
* The FROC score is the mean sensitivity at seven FPPI operating points
  (0.125, 0.25, 0.5, 1, 2, 4, 8 false positives per image).
* Confidence intervals are patient-level bootstrap (1000 resamples, seed 42).

### All-lesions (default) vs. masked (VOI) evaluation

The model is **trained** on marrow-masked labels (the normalisation-bug fix), but
**evaluated against the unmasked "all lesions" ground truth by default**, over
the shipped predictions. The two ground truths are:

* **all lesions** (default) — the cropped-but-unmasked labels
  (`labelsTs_all_lesions`), which keep lesions lying outside the marrow VOI.
  Scoring the unchanged predictions against this fuller GT measures what the model
  can actually detect: missed out-of-VOI lesions count against sensitivity/FROC.
* **masked / VOI** (`--masked`) — the marrow-masked labels (`labelsTs`), i.e. the
  in-scope ground truth behind nnDetection's `test_results_None` / Table 2.

`bootstrap.py`, `froc.py`, `missed_lesions.py`, `size_stratified.py` and
`iou_sensitivity.py` all default to the all-lesions GT and take `--masked` to
switch to the VOI GT (and `--all-lesions` to state the default explicitly). The
bootstrap writes the all-lesions result unsuffixed (`bootstrap_summary_all.csv`)
and the masked result with a `_masked` suffix, so the two never overwrite each
other; its mAP row is read from nnDetection's `test_results_all_lesions`
(default) or `test_results_None` (`--masked`). Generate the unmasked labels with
`preprocessing/crop_mask.py --label-masking unmasked` (see
`preprocessing/README.md`).

## Data availability

Patient images, lesion segmentations and the patient-identifier cross-validation
splits are **not** included; they contain identifiable clinical data and are
available only under a data-use agreement through the study authors.

## License

MIT — see [LICENSE](LICENSE). Set the copyright holder before publishing.
