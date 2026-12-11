# OsteoRena

OsteoRena estimates bone mineral density (BMD, g/cm²) from a chest radiograph and its thoracic spine mask. This repository provides the frozen research pipeline for prediction and evaluation against dual-energy X-ray absorptiometry (DXA).

The pipeline uses two ResNet-18 branches trained by feature transfer from BioMedCLIP. One branch receives the full radiograph. The other receives the radiograph multiplied by the thoracic spine mask. Each branch produces 3,904 features. The combined 7,808 features pass through a fitted standard scaler and a Ridge regressor (α = 10,000).

## Setup

The reference environment used Python 3.10.13 with PyTorch 2.7.1 and CUDA 12.6. Install the Python dependencies in your environment.

```sh
python -m pip install -r requirements.txt
```

Obtain the matching model assets separately from an authorized source and place them at these paths relative to the repository root.

```text
configs/base_training_resolved.yaml
configs/thoracic_training_resolved.yaml
models/base_best.ckpt
models/thoracic_best.ckpt
models/ridge_model.joblib
```

Keep both YAML files byte-for-byte identical to the versions paired with the checkpoints. The loader verifies their SHA-256 hashes. Use model files from a source you trust.

## Input manifest

Provide a CSV with one row per examination. Keep the manifest, images, and masks on your local system. The table describes the PNG input workflow.

| Column | Description |
| --- | --- |
| `center` | Nonempty site label used for per-center evaluation |
| `patient_id` | Nonempty local identifier treated as text, including leading zeros |
| `case_uid` | Unique examination identifier. Optional when each center and patient pair occurs only once |
| `image_path` | Path to an 8-bit grayscale chest radiograph PNG |
| `mask_thoracic_spine_path` | Path to a nonempty thoracic spine mask PNG with the same pixel dimensions |
| `bmd` | Reference DXA BMD in g/cm². Optional for prediction and required for every row in evaluation |

Relative image and mask paths are resolved from the manifest directory. To match the study target, use the BMD of the DXA site with the lowest T-score. For tied T-scores, use the lowest BMD among the tied sites.

## Prediction

```sh
python scripts/predict.py \
  --manifest /path/to/prediction_manifest.csv \
  --output-dir runs/prediction \
  --device cuda:0 --batch-size 32
```

The command writes `predictions.csv`, a run log, and `run_provenance.json`. Use a fresh output directory for each run. Use `--device cpu` for a compatibility check.

## Evaluation

```sh
python scripts/validate_external.py \
  --manifest /path/to/labeled_manifest.csv \
  --output-dir runs/evaluation \
  --device cuda:0 --batch-size 32 --bootstrap-iterations 2000 --seed 42
```

The command writes predictions and pooled and per-center metrics in CSV and JSON. Metrics include MAE, RMSE, R², Pearson and Spearman correlations, absolute-agreement ICC(A,1), and Bland–Altman bias and limits of agreement. The built-in ICC confidence interval uses examination-level resampling. Repeated-examination analyses that require patient-clustered intervals need a separate analysis.

## Data and code scope

Patient data, radiographs, masks, case-level outputs, and trained model assets are kept outside this repository. The repository contains frozen inference and external evaluation code.
