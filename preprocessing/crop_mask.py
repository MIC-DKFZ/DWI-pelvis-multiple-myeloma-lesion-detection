"""Crop-to-marrow and mask: the per-case volume-of-interest step.

A clean, self-contained reference implementation of the VOI step described in
``preprocessing/README.md``. Given one or more co-registered DWI channels, a
left-pelvic bone-marrow mask and the focal-lesion instance-label map for one
patient, it reproduces the operations that turn an acquired study into the
``*_cropped_masked`` nnDetection task inputs:

1.  **Crop** every image channel and the lesion labels to the bounding box of
    the marrow mask (optionally with a fixed voxel margin);
2.  **Mask** out every voxel outside the marrow region in each channel (set to
    the image background value, default 0).

The images are assumed to already be co-registered and on the common grid; this
step does not resample. It depends only on SimpleITK + numpy (see
``requirements.txt``); it does NOT reproduce the study's in-house data ingestion
(MITK project / Excel cohort lists) or the pretrained nnU-Net marrow
segmentation that produces the mask -- those are study-infrastructure specific
and are only described in the README. The marrow mask and lesion labels are
taken as given inputs here.

The channels are always marrow-masked. The lesion labels are written in one of
two ways, selected with ``--label-masking`` (``label_masking=``):

* ``masked`` (default) -- labels masked by the same marrow mask as the channels.
  Use this for the **training** data: keeping the labels consistent with the
  zeroed image avoids an nnDetection normalisation bug at the marrow border
  (nnDetection normalises over a non-zero mask, so a lesion voxel sitting on a
  masked-out / zero image voxel would fall outside that mask and be mishandled).
* ``unmasked`` -- labels cropped but NOT masked. Use this for the **test** set:
  it is the "all lesions" ground truth that keeps lesions outside the marrow VOI,
  so the evaluation can measure what the model actually detects (matched against
  the unchanged predictions; see ``--all-lesions`` in the evaluation scripts).
* ``both`` -- masked labels as ``<case>.nii.gz`` and unmasked as
  ``<case>_unmasked.nii.gz``.

Example
-------
    python preprocessing/crop_mask.py \
        --images b50.nii.gz b800.nii.gz adc.nii.gz \
        --marrow marrow_mask.nii.gz \
        --labels lesions.nii.gz \
        --out-dir out --case-id CASEID \
        --channel-names 0000 0001 0002

writes ``out/CASEID_0000.nii.gz`` ... and ``out/CASEID.nii.gz`` (labels).
"""
import os
import argparse

import numpy as np
import SimpleITK as sitk


def _marrow_bbox(mask, margin=0):
    """Inclusive (start, size) index bounds of the non-zero region of ``mask``.

    ``margin`` expands the box by that many voxels per side, clipped to the image.
    Returns ``(start_xyz, size_xyz)`` in SimpleITK index order, or ``None`` when
    the mask is empty.
    """
    arr = sitk.GetArrayFromImage(mask) > 0          # (z, y, x)
    if not arr.any():
        return None
    nz = np.argwhere(arr)                           # rows of (z, y, x)
    lo_zyx = nz.min(axis=0)
    hi_zyx = nz.max(axis=0)                          # inclusive
    shape_zyx = np.array(arr.shape)
    lo_zyx = np.maximum(lo_zyx - margin, 0)
    hi_zyx = np.minimum(hi_zyx + margin, shape_zyx - 1)
    # SimpleITK index order is (x, y, z): reverse.
    start_xyz = [int(v) for v in lo_zyx[::-1]]
    size_xyz = [int(v) for v in (hi_zyx - lo_zyx + 1)[::-1]]
    return start_xyz, size_xyz


def process_case(image_paths, marrow_path, labels_path, out_dir, case_id,
                 channel_names=None, margin=0, background=0.0,
                 label_masking="masked"):
    """Crop / mask one patient and write the nnDetection inputs.

    Parameters
    ----------
    image_paths : list[str]  co-registered channel NIfTIs, in channel order.
    marrow_path : str         bone-marrow mask NIfTI (crop + mask source).
    labels_path : str or None focal-lesion instance labels NIfTI.
    out_dir, case_id : str    outputs go to ``<out_dir>/<case_id>_<ch>.nii.gz``
                              and ``<out_dir>/<case_id>.nii.gz`` for the labels.
    channel_names : list[str] per-channel suffixes (default 0000, 0001, ...).
    margin : int              voxels added per side around the marrow bbox.
    background : float        value written outside the marrow region.
    label_masking : str       how to write the cropped labels:
                              ``"masked"``   -> marrow-masked labels (training; avoids
                                               the normalisation bug) as ``<case>.nii.gz``;
                              ``"unmasked"`` -> cropped-but-unmasked labels (the test-set
                                               "all lesions" GT) as ``<case>.nii.gz``;
                              ``"both"``     -> masked as ``<case>.nii.gz`` and unmasked as
                                               ``<case>_unmasked.nii.gz``.
    """
    os.makedirs(out_dir, exist_ok=True)
    if channel_names is None:
        channel_names = [f"{i:04d}" for i in range(len(image_paths))]
    if len(channel_names) != len(image_paths):
        raise ValueError("channel_names must match the number of images")

    marrow = sitk.ReadImage(marrow_path)
    bbox = _marrow_bbox(marrow, margin=margin)
    if bbox is None:
        raise ValueError(f"marrow mask {marrow_path} is empty for {case_id}")
    start, size = bbox

    marrow_crop = sitk.RegionOfInterest(marrow, size, start)
    marrow_np = sitk.GetArrayFromImage(marrow_crop) > 0     # (z, y, x) boolean

    for path, suffix in zip(image_paths, channel_names):
        img = sitk.ReadImage(path, sitk.sitkFloat32)
        crop = sitk.RegionOfInterest(img, size, start)
        arr = sitk.GetArrayFromImage(crop)
        arr[~marrow_np] = background                        # mask outside marrow
        masked = sitk.GetImageFromArray(arr)
        masked.CopyInformation(crop)
        sitk.WriteImage(masked, os.path.join(out_dir, f"{case_id}_{suffix}.nii.gz"))

    if labels_path is not None:
        if label_masking not in ("masked", "unmasked", "both"):
            raise ValueError("label_masking must be 'masked', 'unmasked' or 'both'")
        lab = sitk.ReadImage(labels_path)
        lab_crop = sitk.RegionOfInterest(lab, size, start)
        if label_masking in ("unmasked", "both"):
            # cropped but NOT masked -> the test-set "all lesions" GT
            unmasked_name = f"{case_id}_unmasked.nii.gz" if label_masking == "both" \
                else f"{case_id}.nii.gz"
            sitk.WriteImage(lab_crop, os.path.join(out_dir, unmasked_name))
        if label_masking in ("masked", "both"):
            # marrow-masked labels -> training GT (keeps labels consistent with the
            # zeroed image, avoiding the nnDetection normalisation bug at the border)
            lab_arr = sitk.GetArrayFromImage(lab_crop)
            lab_arr[~marrow_np] = 0
            lab_masked = sitk.GetImageFromArray(lab_arr)
            lab_masked.CopyInformation(lab_crop)
            sitk.WriteImage(lab_masked, os.path.join(out_dir, f"{case_id}.nii.gz"))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", nargs="+", required=True,
                   help="co-registered channel NIfTIs, in channel order")
    p.add_argument("--marrow", required=True, help="bone-marrow mask NIfTI")
    p.add_argument("--labels", default=None, help="focal-lesion instance labels NIfTI")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--case-id", required=True)
    p.add_argument("--channel-names", nargs="+", default=None,
                   help="per-channel suffixes (default 0000 0001 ...)")
    p.add_argument("--margin", type=int, default=0,
                   help="voxels added per side around the marrow bounding box")
    p.add_argument("--background", type=float, default=0.0,
                   help="value written outside the marrow region (default 0)")
    p.add_argument("--label-masking", choices=("masked", "unmasked", "both"),
                   default="masked",
                   help="masked = training GT (bug fix); unmasked = test-set 'all "
                        "lesions' GT; both = write both (default masked)")
    a = p.parse_args()
    process_case(a.images, a.marrow, a.labels, a.out_dir, a.case_id,
                 channel_names=a.channel_names, margin=a.margin,
                 background=a.background, label_masking=a.label_masking)
    print(f"wrote {a.case_id} ({len(a.images)} channels) to {a.out_dir}")


if __name__ == "__main__":
    main()
