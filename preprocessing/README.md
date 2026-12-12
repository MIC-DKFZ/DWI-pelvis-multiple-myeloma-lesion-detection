# Preprocessing pipeline

This describes the study-specific preprocessing that turns the acquired
whole-body DWI into the nnDetection task inputs. Patient images cannot be
redistributed, so no image data are included here; the steps and parameters are
documented so the pipeline can be rebuilt on an equivalent dataset.

## 1. Source series → NIfTI

For each examination the axial DWI series are converted to NIfTI:

* **b = 50 s/mm²** (`B50`) and **b = 800 s/mm²** (`B800`) trace-weighted images;
* the corresponding **ADC** map.

The three volumes are resampled onto a common grid.

## 2. Volume-of-interest cropping and masking (left hemipelvis)

All images are cropped to a volume of interest encompassing the **left hip
bone**, to focus the detector on the annotated region. The left pelvic bone
marrow is localised automatically with a **pretrained nnU-Net bone-marrow
segmentation model operating on the ADC map** (see refs [17, 18] in the
manuscript; the in-house ADC pelvic-marrow segmentation task is `Dataset901`).
The resulting mask is used to:

1. crop every channel to the bounding box of the segmented marrow, and
2. mask out voxels outside the marrow region,

giving the `*_cropped_masked` task variants used throughout. After cropping and
masking the grid matches the nnDetection target spacing
`[6.0, 1.797, 1.797]` mm (z, y, x); the masked grid is identical to the
preprocessed grid used at training time.

## 3. nnDetection dataset assembly

Each configuration is packaged as an nnDetection task:

* **channels** correspond to the configuration (1–3 of {b50, b800, ADC}),
  stacked in the order given in `../training/README.md`;
* **labels** are instance segmentations of the focal lesions (one integer label
  per lesion); nnDetection derives detection bounding boxes from them
  (`annotation_style: seg`, single foreground class `Lesion`);
* the train/test split follows the fixed cross-validation partition
  (`splits.json`, not included here because it lists patient identifiers).

The exact per-channel stacking, labels and spacing for every task are recorded
in the copied `config.yaml` / `plan.json` files under `../training/configs/`.

## Note on data availability

Raw and derived patient images, the segmentation masks and the
patient-identifier split files are **not** part of this release. They contain
identifiable clinical data and are available only under a data-use agreement
through the study authors.
