# Training configurations

The seven input configurations were trained with
[nnDetection](https://github.com/MIC-DKFZ/nnDetection) (RetinaUNet, 3-D) using
**identical** cross-validation partitions, augmentation, optimiser, schedule and
network architecture. The configurations differ **only** in the number of input
channels. Each `configs/<TaskXXX>/` folder contains, verbatim, the files
nnDetection wrote for that model:

| file | what it is |
|------|------------|
| `config.yaml` | the fully resolved training configuration (augmentation, optimiser, schedule, network, data) |
| `plan.json` | the dataset plan (target spacing, normalisation, patch size, fingerprint) |
| `plan_inference.json` | the consolidated inference plan (model selection / ensembling, test-time settings) |

Environment snapshots shared by all models:
`nndetection_requirements_pip.txt`, `nndetection_requirements_conda.txt`.

## Configuration → input channels

| Folder | Label | Channels |
|--------|-------|----------|
| `Task953_DWI_B_low_cropped_masked` | B₅₀ | b=50 |
| `Task954_DWI_B_high_cropped_masked` | B₈₀₀ | b=800 |
| `Task955_ADC_cropped_masked` | ADC | ADC |
| `Task957_DWI_B_low_and_DWI_B_high_cropped_masked` | B₅₀+B₈₀₀ | b=50, b=800 |
| `Task951_DWI_B_low_ADC_cropped_masked` | B₅₀+ADC | b=50, ADC |
| `Task952_DWI_B_high_and_ADC_cropped_masked` | B₈₀₀+ADC | b=800, ADC |
| `Task959_DWI_B_low_and_DWI_B_high_and_ADC_cropped_masked` | B₅₀+B₈₀₀+ADC | b=50, b=800, ADC |

Key shared settings (from `config.yaml` / `plan.json`): 5-fold CV, 50 epochs,
2500 train / 100 val batches per epoch, initial LR 0.01, MRI z-score
normalisation, target spacing `[6.0, 1.797, 1.797]` mm (z, y, x). Labels: a
single foreground class, `Lesion`, with instance (`seg`) annotations.

## Reproducing training

With nnDetection installed and the task data prepared in nnDetection format
(see `../preprocessing/README.md`):

```bash
nndet_prep   TaskXXX
nndet_train  TaskXXX -o exp.fold=0   # repeat folds 0..4
nndet_consolidate TaskXXX RetinaUNet2SMV002_D3V002_3d --sweep_boxes
nndet_predict TaskXXX RetinaUNet2SMV002_D3V002_3d --fold -1
```

> Note: the authoritative configuration ↔ model mapping is the folder name and
> the `TASKS` table in `../config.py`. The `data.task` string embedded inside a
> few `config.yaml` files reflects the template they were derived from and is
> not always updated; ignore it in favour of the folder name.
