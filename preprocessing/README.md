# Preprocessing pipeline

This describes the study-specific preprocessing that turns the acquired
whole-body DWI into the nnDetection task inputs. Patient images cannot be
redistributed, so no image data are included here; the steps and parameters are
documented so the pipeline can be rebuilt on an equivalent dataset.

## 1. Volume-of-interest cropping and masking (left hemipelvis)

All images are cropped to a volume of interest encompassing the **left hip
bone**, to focus the detector on the annotated region. The left pelvic bone
marrow is localised automatically with a **pretrained nnU-Net bone-marrow
segmentation model operating on the ADC map** (see refs [17, 18] in the
manuscript; the in-house ADC pelvic-marrow segmentation task is `Dataset901`).
The resulting mask is used to:

1. crop every channel to the bounding box of the segmented marrow, and
2. mask out voxels outside the marrow region,

giving the `*_cropped_masked` task variants used throughout. The channels are
already co-registered on the common grid, which matches the nnDetection target
spacing `[6.0, 1.797, 1.797]` mm (z, y, x), so this step only crops and masks
and does **not** resample; the masked grid is identical to the preprocessed grid
used at training time.

A clean, self-contained reference implementation of this crop + mask step is
provided in [`crop_mask.py`](crop_mask.py). Given the channel NIfTIs, the marrow
mask and the lesion instance-label map for one patient, it crops everything to
the marrow bounding box and zeroes out the voxels outside the marrow in the
channels. It depends only on SimpleITK + numpy and takes the marrow mask and
lesion labels as given inputs — it does not reproduce the in-house MITK/Excel
ingestion or the pretrained nnU-Net marrow segmentation that produces the mask,
which are described in prose above.

The **lesion labels** are written in one of two ways, chosen with
`--label-masking`:

* **`masked` (training)** — labels are masked by the same marrow mask as the
  channels. Masking the labels too keeps them consistent with the zeroed image
  and avoids an nnDetection non-zero-mask normalisation bug at the marrow border
  (a lesion voxel sitting on a masked-out / zero image voxel would otherwise fall
  outside the normalisation mask). Use this for the training set.
* **`unmasked` (test)** — labels are cropped but **not** masked, so lesions lying
  outside the marrow VOI are kept. This is the "all lesions" ground truth that
  lets the evaluation measure what the model can actually detect (the same
  predictions scored against the fuller GT; see `--all-lesions` in
  `../evaluation/`). Use this for the test set.
* **`both`** — writes the masked labels as `<case>.nii.gz` and the unmasked ones
  as `<case>_unmasked.nii.gz`.

```bash
# training case: marrow-masked labels (default)
python preprocessing/crop_mask.py \
    --images b50.nii.gz b800.nii.gz adc.nii.gz \
    --marrow marrow_mask.nii.gz --labels lesions.nii.gz \
    --out-dir out/labelsTr --case-id CASEID --channel-names 0000 0001 0002 \
    --label-masking masked

# test case: unmasked "all lesions" labels, placed in the parallel directory
# that config.labels_dir(task, all_lesions=True) reads (labelsTs_all_lesions)
python preprocessing/crop_mask.py \
    --images b50.nii.gz b800.nii.gz adc.nii.gz \
    --marrow marrow_mask.nii.gz --labels lesions.nii.gz \
    --out-dir out/labelsTs_all_lesions --case-id CASEID --channel-names 0000 0001 0002 \
    --label-masking unmasked
```

## The normalisation bug (why training and test labels are masked differently)

nnDetection inherits nnU-Net's intensity normalisation, which is computed over a
**non-zero mask**: voxels equal to the background value (`0`) are taken to lie
outside the imaged region and are *excluded* when the per-image statistics
(mean / standard deviation, foreground intensity properties) are estimated. This
is the usual assumption that a scan's zero padding is "not body".

Our VOI step breaks that assumption for the **labels**. After cropping to the
marrow bounding box we set every voxel outside the marrow mask to `0` in the
image channels. The focal-lesion annotations, however, were drawn on the
original scan, and some lesions straddle the marrow boundary — so part of a
lesion label can land on image voxels we have just zeroed. Those label voxels now
mark "lesion" at a location the preprocessing treats as *outside the image*: the
label map and the non-zero mask nnDetection builds from the channels no longer
agree. At the marrow border this inconsistency corrupted the preprocessing —
lesion voxels sat in a region excluded from normalisation and from the
foreground/box derivation, producing wrong training targets (and, in the
original run, the "bug" that the corrected `*_no_bug` / `*_cropped_masked`
datasets were regenerated to avoid).

**The fix — mask the training labels too.** Running `crop_mask.py` with
`--label-masking masked` applies the *same* marrow mask to the lesion labels that
is applied to the channels. Every surviving label voxel then sits on a non-zero
image voxel, so the label map is consistent with the non-zero normalisation mask
and the derived boxes are correct. This is what the training data use.

**Why the test labels are *not* masked.** Masking the labels also deletes the
parts of lesions that lie outside the marrow VOI. That is correct for *training*
(the network only ever sees masked input), but it would flatter the model at
*evaluation*: a lesion the model genuinely failed to find because it lay outside
the VOI would simply vanish from the ground truth. To measure what the model can
actually detect we evaluate against the **unmasked** labels
(`--label-masking unmasked` → `labelsTs_all_lesions`), so out-of-VOI lesions stay
in the ground truth and count as misses. This is the default evaluation GT; see
"All-lesions (default) vs. masked (VOI) evaluation" in the top-level README.

## 2. nnDetection dataset assembly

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
