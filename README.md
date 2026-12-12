# Focal-lesion detection in multiple myeloma from whole-body DWI

Study-specific preprocessing, training configurations and evaluation code for the
nnDetection-based detection of myeloma focal lesions (FL) across seven diffusion
input configurations (b=50, b=800, ADC and their combinations).

This repository is a **reproducibility companion** to the paper. It contains the
code and configurations needed to retrace the analysis; it does **not** contain
patient data (see *Data availability* below). The detector itself is
[nnDetection](https://github.com/MIC-DKFZ/nnDetection), which is publicly
available — only the study-specific pieces are collected here.

## Layout

```
config.py                     # paths + the config/threshold table (edit DWI_PROJECT_ROOT)
preprocessing/README.md       # DICOM->NIfTI, left-hemipelvis VOI crop/mask, dataset assembly
training/
  README.md                   # how the 7 models were trained
  configs/TaskXXX/            # verbatim nnDetection config.yaml / plan.json per model
  nndetection_requirements_*  # environment snapshots
evaluation/
  detection_core.py           # box handling + IoU matching primitives (shared)
  missed_lesions.py           # sensitivity + % patients with >=1 missed lesion (S2/S3 row)
  size_stratified.py          # sensitivity by lesion size, <=15 vs >15 mm (Table S4)
  iou_sensitivity.py          # sens/prec/F1 at IoU 0.1/0.25/0.5 (Table S6)
  froc.py                     # FROC curve + score, 7 FPPI operating points (Figure S2)
figures/
  figure4_pairwise_heatmaps.py  # Figure 4 pairwise-comparison heatmaps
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
python -m evaluation.missed_lesions
python -m evaluation.size_stratified
python -m evaluation.iou_sensitivity
python -m evaluation.froc
python figures/figure4_pairwise_heatmaps.py   # writes Figure4_pairwise_heatmaps.{png,pdf}
```

### Conventions worth knowing

* nnDetection stores boxes as `[z1, y1, z2, y2, x1, x2]`; the code reorders them
  to `[x1, y1, x2, y2, z1, z2]` (see `evaluation/detection_core.py`).
* A reference lesion counts as detected at **3-D IoU ≥ 0.1**, with reference
  boxes padded by one voxel per side.
* Threshold-dependent metrics use the **F2-optimal per-model operating
  thresholds** in `config.TASKS`.
* The FROC score is the mean sensitivity at seven FPPI operating points
  (0.125, 0.25, 0.5, 1, 2, 4, 8 false positives per image).
* Confidence intervals are patient-level bootstrap (1000 resamples, seed 42).

## Data availability

Patient images, lesion segmentations and the patient-identifier cross-validation
splits are **not** included; they contain identifiable clinical data and are
available only under a data-use agreement through the study authors.

## License

MIT — see [LICENSE](LICENSE). Set the copyright holder before publishing.
