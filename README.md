# Deep-PIRA time-to-event model

This repository contains a PyTorch Lightning implementation of a deep-learning model for time-to-event prediction from brain MRI. The supplied 2D configuration uses two MRI channels (FLAIR and T1/MPRAGE), an EfficientNet-B0 image encoder, and predicts a discrete survival curve. The repository also contains 3D model code and several experimental scripts.

This README documents the code and files available in this checkout. Some MRI preprocessing steps used to create the model's `*_mni.nii.gz` inputs are **not included**. See [MRI input preparation](#mri-input-preparation-and-limitations) before applying the model to new scans.

## Contents

- [Repository layout](#repository-layout)
- [Requirements and installation](#requirements-and-installation)
- [Checkpoint files](#checkpoint-files)
- [Input data and fold CSVs](#input-data-and-fold-csvs)
- [MRI input preparation and limitations](#mri-input-preparation-and-limitations)
- [Run test-only evaluation](#run-test-only-evaluation)
- [Predict for new patients without retraining](#predict-for-new-patients-without-retraining)
- [Train or retrain](#train-or-retrain)
- [Outputs](#outputs)
- [Troubleshooting](#troubleshooting)

## Repository layout

```text
time_to_event/
├── environment.yml                 # Conda environment definition
├── foldv10_pira_0.csv ... _4.csv   # Original fold CSVs
├── foldv10_pira_mnt_0.csv ... _4.csv # Example path-adjusted fold CSVs
└── time_to_event/
    ├── survival_lightning.py       # Main training and labelled test/evaluation script
    ├── predict_images.py           # Prediction helper in this working copy
    ├── dataset.py                  # NIfTI loading, intensity scaling, data loaders
    ├── data_utils.py               # Axial patch extraction and padding
    ├── network.py                  # Image encoders
    ├── utils.py                    # Argument parsing, losses and utilities
    ├── cfg_2d_lig2.yaml            # Configuration used by the supplied five 2D checkpoints
    └── survival/
        ├── pirav10_1lfirst_2d_0.ckpt ... _4.ckpt
        └── pirav10_1lfirst_2d/     # Logged test predictions and Lightning logs
```

Run commands from the inner `time_to_event/` directory unless stated otherwise. The scripts use relative paths such as `./survival/` and the YAML path, so the current working directory matters.

## Requirements and installation

The supplied `environment.yml` targets Python 3.10 and pins versions to avoid incompatibilities encountered with the older project code (including `pkg_resources`, NumPy 2, and SciPy 1.14+ changes).

From the repository root:

```bash
conda env create -f environment.yml
conda activate deep-pira-env
```

Confirm the interpreter and key packages:

```bash
which python
python --version
python -c "import torch, pytorch_lightning, nibabel, pycox, scipy; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available(), 'Lightning', pytorch_lightning.__version__, 'SciPy', scipy.__version__)"
```

Then enter the script directory:

```bash
cd time_to_event
```

The environment file installs a CUDA-enabled PyTorch build. On a computer without a compatible NVIDIA GPU, use a CPU-compatible PyTorch installation instead; the scripts can select CPU for inference, but this exact Conda environment may need adjustment for the machine.

The first run of the original `survival_lightning.py` can try to download ImageNet EfficientNet weights while constructing the model, even when a trained checkpoint will subsequently be loaded. This requires network access to the PyTorch model host. `predict_images.py` explicitly disables that download because the complete trained weights are in its checkpoints.

## Checkpoint files

The supplied 2D model configuration has `base_out: pirav10_1lfirst_2d` and `n_folds: 5`. The corresponding checkpoint files should be in `time_to_event/survival/`:

```text
pirav10_1lfirst_2d_0.ckpt
pirav10_1lfirst_2d_1.ckpt
pirav10_1lfirst_2d_2.ckpt
pirav10_1lfirst_2d_3.ckpt
pirav10_1lfirst_2d_4.ckpt
```

These are five fold models. They are sufficient for the provided test-only run and prediction helper; you do not need to train again if all five are present and compatible with the code/configuration. They are cross-validation fold models, not a separately documented model retrained once on every subject.

Check them with:

```bash
ls -lh survival/pirav10_1lfirst_2d_*.ckpt
```

Keep the checkpoints and the matching configuration together. The code's architecture and tensor dimensions must agree with the checkpoint. Do not substitute the 3D or other YAML configuration when loading these 2D checkpoints.

## Input data and fold CSVs

### Fold-file naming convention

`survival_lightning.py` expects one CSV per fold, named using a shared prefix followed by `_0.csv` through `_4.csv`. For example:

```text
foldv10_pira_mnt_0.csv
foldv10_pira_mnt_1.csv
foldv10_pira_mnt_2.csv
foldv10_pira_mnt_3.csv
foldv10_pira_mnt_4.csv
```

Pass the common prefix without the fold number or `.csv`; for these files, that prefix is `../foldv10_pira_mnt` when the current directory is the inner `time_to_event/` folder.

The expected columns for the supplied fold CSVs are:

| Column | Meaning in the supplied data | Used by the script |
|---|---|---|
| `flair` | Path to 3D FLAIR NIfTI | Yes, image channel 1 |
| `mprage` | Path to 3D T1/MPRAGE NIfTI | Yes, image channel 2 |
| `event` | Event indicator: `1` event observed, `0` censored | Yes, for labelled test/evaluation |
| `time` | Follow-up/event time in the model's time units (years in the supplied folds) | Yes, for labelled test/evaluation |
| `sap_vh` | Subject identifier | Used in saved predictions |
| `session` | Imaging session identifier | Not needed by the model computation |
| `age` | Age field | Loaded by the data code; not used by the supplied image-only config (`add_clin: False`) |
| `parc` | Optional parcellation path | Not used by the supplied image-only 2D loader |

The loader indexes these columns positionally as well as by the headers. Keep the original column order and all expected fields when preparing fold CSVs. Ensure each row's FLAIR and MPRAGE belong to the same patient/session and that the files exist and are readable. CSV paths may be absolute or relative to the process's working directory; absolute paths are less ambiguous.

The five CSVs define the test fold for each experiment. The script also builds training and validation data from the other folds when it is allowed to train. Do not make five copies of one cohort and call them folds: retain the intended patient-level divisions to avoid leakage.

### Example path-adjusted fold files

The `foldv10_pira_mnt_*.csv` files in this checkout point to a local mount such as `/mnt/disc_dades/metoms_xnat_2/...`. Use the path prefix that actually exists on your computer. The script's optional `--dades_root` only rebases paths that start exactly with `/dades/`; it does not rewrite paths beginning `/dades_real/`. Therefore, for `/dades_real/...` entries, prepare corrected CSV copies or use paths already pointing to your local mount.

Example quick file check (change the prefix to your set):

```bash
for f in ../foldv10_pira_mnt_{0..4}.csv; do
  test -s "$f" && echo "OK: $f" || echo "MISSING/EMPTY: $f"
done
```

## MRI input preparation and limitations

### What the model code does to MRI files

For each CSV row, `dataset.py` loads the FLAIR and MPRAGE NIfTI files with NiBabel, reorients each to closest canonical orientation, converts the voxel values to floating point, and independently scales each image using its 1st and 99th intensity percentiles. The implementation computes `(image - p1) / (p99 - p1)`; it does not clip intensities outside that range. The supplied YAML then extracts 40 axial slices around voxel center `[99, 117, 95]`, using a configured in-plane patch size of `144 × 184`; data outside the available image extent is padded.

These are input normalization and patch extraction steps. They do **not** perform registration, MNI normalization, voxel-spacing resampling, bias-field correction, denoising, or skull stripping.

### Requirements for a usable image pair

For the supplied 2D model, provide:

1. One 3D FLAIR NIfTI and one 3D T1/MPRAGE NIfTI for the same scan/session.
2. Both images in the same anatomical space and voxel grid: matching array dimensions and compatible NIfTI affines. A canonical reorientation alone does not align two independently acquired scans.
3. Images whose anatomy, orientation, voxel dimensions, and coverage are compatible with the training data and its center/slice settings. The fold paths refer to files named `flair2D_mni.nii.gz` and `mprage_mni.nii.gz`, indicating MNI-space inputs, but the exact template, target voxel size, registration settings, and interpolation details are not documented in the available model code.
4. Non-empty, finite intensity values with a usable percentile range.

The prediction helper (`predict_images.py`) checks that the FLAIR and MPRAGE have matching shapes and affines. The original `survival_lightning.py` loader does not perform this pairwise alignment check. A successful run therefore does not prove that independently sourced images were registered correctly.

### What the accompanying preprocessing scripts establish

The additional `database_scripts.zip` and scripts reviewed alongside this repository show examples of N4 bias correction, HD-BET skull stripping, affine FLAIR-to-T1 registration, and canonical reorientation. The MATLAB/SPM script reslices parcellations for QC/analysis; `mosaic.py` makes segmentation overlay mosaics. These are useful clues but do not document the complete pipeline that produced the model's `*_mni.nii.gz` inputs. In particular, no verified MNI-template registration/resampling recipe or matching template file was found in the supplied scripts.

Do not apply those steps blindly to images already named/processed as MNI inputs: doing so could change their intensity or spatial distribution. For new raw scans, obtain and validate the original MNI preprocessing recipe (including reference template, registration target, spacing, interpolation, and modality order) before interpreting predictions as comparable to the trained model. The repository alone is not enough to reconstruct that part faithfully.

## Run test-only evaluation

`-only_test` selects the input CSV prefix; **by itself it does not guarantee that training is disabled**. Add `--test_only` to require pre-existing checkpoint files and make the script fail immediately if any fold checkpoint is missing.

From `time_to_event/time_to_event/`:

```bash
conda activate deep-pira-env
cd /path/to/time_to_event/time_to_event
python survival_lightning.py \
  -cfg_file cfg_2d_lig2.yaml \
  -only_test ../foldv10_pira_mnt \
  --test_only
```

Before running, verify that the checkpoint names match `base_out` and `n_folds` in the YAML and that all five CSVs exist. The script tests one fold per experiment and writes prediction/metric outputs under `survival/`.

If the paths in a fold CSV start with `/dades/`, you can supply its local root with `--dades_root /path/to/local/dades`. This only handles that exact prefix. It does not rewrite `/dades_real/...` or arbitrary path prefixes.

### Difference between the two test flags

- `-only_test PREFIX`: load `PREFIX_0.csv` … `PREFIX_4.csv` as the fold CSVs; the model may still train if a fold checkpoint is missing.
- `--test_only`: require every expected checkpoint and never enter the training branch. Use this for a guaranteed test-only run.

## Predict for new patients without retraining

The `predict_images.py` helper in this working copy accepts a CSV of new processed pairs and uses all five checkpoints. It does not require `event`, `time`, `age`, or `parc` for ordinary prediction. This helper is separate from the original labelled evaluation flow and expects scans already prepared in compatible space.

Create a CSV such as `new_images.csv`:

```csv
patient_id,flair,mprage
case001,/data/case001/flair2D_mni.nii.gz,/data/case001/mprage_mni.nii.gz
case002,/data/case002/flair2D_mni.nii.gz,/data/case002/mprage_mni.nii.gz
```

Then, from the inner `time_to_event/` directory:

```bash
python predict_images.py \
  --input_csv /path/to/new_images.csv \
  --output_csv /path/to/predictions.csv \
  --config cfg_2d_lig2.yaml \
  --checkpoints_dir survival \
  --device cuda
```

Use `--device cpu` if CUDA is unavailable. The output contains each fold's survival probability and event risk at configured time points, plus the median across the five fold models. Event risk is `1 - survival probability`. This five-fold median is a summary across the available CV models; it is not a separately fitted all-data model and the code does not report a calibrated uncertainty interval.

Optional correctness assessment is available only when outcome labels and follow-up are known. Add both `event` and `time` columns to the input CSV, then specify a horizon that is on the configured year grid and a risk cutoff:

```bash
python predict_images.py \
  --input_csv labelled_images.csv \
  --output_csv scored_predictions.csv \
  --config cfg_2d_lig2.yaml \
  --checkpoints_dir survival \
  --device cuda \
  --horizon 5 \
  --risk_threshold 0.5
```

`event` must be `0` (censored) or `1` (event); `time` is follow-up/event time in years. A patient censored before the requested horizon has unknown status there and is not scored as correct/incorrect. The threshold is a user-specified cutoff, not a validated clinical decision threshold.

**Availability note:** `predict_images.py` is present in this inspected working copy but is not tracked in the repository's current Git status. If you are using a clean clone or distributing this project, verify that this file is included; otherwise this optional command will not be available.

## Train or retrain

Training is controlled by the YAML and performed by the same `survival_lightning.py` script. Do not add `--test_only`. For example:

```bash
python survival_lightning.py \
  -cfg_file cfg_2d_lig2.yaml \
  -only_test ../foldv10_pira
```

The `-only_test` argument name is historical: it supplies the fold CSV prefix. It does **not** mean prediction-only. Without `--test_only`, each fold with an existing `survival/<base_out>_<fold>.ckpt` is loaded; a fold with no such file is trained. If intending a fresh full training run, first choose a new `base_out` or carefully back up existing checkpoints and outputs so old fold files are not mixed with newly trained ones. Review the source's fold logic and CSVs before training: it creates a test fold and a neighboring validation fold, with remaining folds concatenated for training.

Key YAML settings in `cfg_2d_lig2.yaml`:

| Setting | Current value | Role |
|---|---:|---|
| `base_out` | `pirav10_1lfirst_2d` | Checkpoint/output name prefix |
| `n_folds` | `5` | Number of fold CSVs/models |
| `dims` | `2` | 2D axial model path |
| `n_ch` | `2` | FLAIR and T1 input channels |
| `arch` | `effi` | EfficientNet-based image encoder |
| `ps` | `[144, 184, 152]` | Configured patch dimensions; 2D loader uses first two dimensions plus a one-slice depth |
| `center` | `[99, 117, 95]` | Voxel center for patch/slice selection |
| `slcs` / `step` | `40` / `1` | 40 axial slices sampled per scan at test time |
| `n_intervals` | `13` | Discrete survival output intervals |
| `epochs` | `150` | Maximum training epochs |
| `patience` | `7` | Early-stopping patience |
| `lr` | `0.00001` | Learning rate |

Only change the model architecture, input channel count, dimensions, intervals, or preprocessing parameters if you intend to retrain and understand the compatibility implications. Changing them generally prevents use of the supplied checkpoints.

## Outputs

The main script uses `survival/` relative to the current working directory. Expected checkpoint paths are:

```text
survival/<base_out>_0.ckpt
...
survival/<base_out>_4.ckpt
```

Labelled test runs write per-fold prediction CSVs under:

```text
survival/<base_out>/pred_<base_out>_<fold>.csv
```

Lightning logs are stored under `survival/<base_out>/version_*/`. The exact logged metrics depend on labels and follow-up in the test fold. Evaluation includes survival concordance and integrated Brier score; the supplied environment pins SciPy to 1.13.1 because the installed Pycox code calls `scipy.integrate.simps`, removed in SciPy 1.14.

## Troubleshooting

### `FileNotFoundError` for a NIfTI path

Check the exact path in every fold CSV, including capitalization and subdirectories. Linux paths are case-sensitive. Test a row with `ls -l /full/path/to/file.nii.gz`. Make sure the remote data mount is active and accessible.

### Test-only says a checkpoint is missing

Check `base_out`, `n_folds`, and checkpoint location. For the supplied config the script expects five files named `pirav10_1lfirst_2d_0.ckpt` through `_4.ckpt` in `time_to_event/survival/`. `--test_only` deliberately stops instead of training when one is missing.

### `pkg_resources` missing or Lightning import fails

Activate the intended Conda environment and check `setuptools`:

```bash
python -c "import setuptools; print(setuptools.__version__)"
```

Use the provided environment with `setuptools<81`; very new setuptools releases no longer provide the compatibility API used by the installed Lightning version.

### `scipy.integrate.simps` missing

This indicates an incompatible SciPy version for the installed Pycox release. Use the environment's SciPy 1.13.1 pin (or another compatible version below 1.14), then restart the process.

### PyTorch checkpoint says `Weights only load failed`

Newer PyTorch versions changed checkpoint loading defaults. These checkpoints contain pickled project classes such as `utils.AttrDict`; only load them if you trust their source. Prefer the pinned PyTorch 2.0.1 environment. The environment override `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` can make older Lightning loaders use the legacy trusted-checkpoint behavior, but it relaxes PyTorch's safe-unpickling protection and should only be used for trusted checkpoints.

### CUDA / torchvision warning

The warning about `torchvision.io` failing to load may not affect this model, which uses torchvision's EfficientNet model rather than image file I/O. Check that PyTorch sees the GPU with `python -c "import torch; print(torch.cuda.is_available())"`. For CPU use, set `--device cpu` with `predict_images.py`; the legacy evaluation script selects its accelerator from the YAML/device and installed hardware.

### Test crashes while calculating integrated Brier score

Use the pinned compatible SciPy version. The MRI pass may complete before this metric calculation fails; fix the environment and rerun evaluation to produce complete output files.

## Reproducibility and interpretation notes

- Keep the checkpoint set, YAML, fold CSVs, preprocessing version, and source revision together.
- Use the same modality order as the fold data: FLAIR first, T1/MPRAGE second.
- Keep folds patient-separated and use the intended cohort splits.
- Preserve test labels and follow-up values for evaluation. They are not needed for unlabeled prediction with the optional helper.
- Prediction outputs are model estimates, not clinical decisions. This repository does not document a clinical operating threshold or the full MNI preprocessing pipeline.
- Before reporting a replication, verify the preprocessing provenance and compare NIfTI shapes, voxel sizes, affine matrices, orientations, and representative overlays against the original cohort.
