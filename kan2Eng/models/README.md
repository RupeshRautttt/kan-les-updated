# Saved models

This folder holds the traditional-ML classifiers used by the app. It starts
empty: models are **not** trained at startup and no model is shipped with the
code. Train them from a labelled dataset (see `../DATASET.md`):

```bash
.venv/Scripts/python.exe scripts/train_ml_models.py --dataset data/kannada-chars
```

## Files

| File | Produced by | Contents |
| --- | --- | --- |
| `svm_hog.joblib` | `train_ml_models.py` | `{"estimator": Pipeline, "kind", "pca", "image_side", "cell_size", "labels"}` |
| `knn_hog.joblib` | same | scikit-learn pipeline for KNN |
| `random_forest_hog.joblib` | same | scikit-learn pipeline for Random Forest |
| `*_pca.joblib` | same | the same algorithms with `PCA` inside the pipeline |
| `pca.joblib` | same | the fitted `PCA` of the best PCA variant |
| `classes.json` | same | sorted class labels, for reference |
| `manifest.json` | same | dataset summary, split strategy, per-model metrics and timings |
| `labels.json` | **you**, optionally | class-name → Kannada character map used to form text |

`manifest.json` contains only measured values from the recorded held-out split.
If it is absent while `.joblib` files are present, the app still loads the
models, but `/api/status` will not have training metadata.

## How the app uses them

`kannada_lens/ml_recognition.py` looks for the filenames above at import time
(`config.ML_MODELS_DIR`, overridable with `KANNADA_LENS_ML_MODELS`) and registers
one engine per file: `ml-svm`, `ml-knn`, `ml-rf`, plus `-pca` variants. They are
ordered before `indicocr`, `tesseract` and `easyocr`, so a trained ML model is
the default recognizer.

No model found → no ML engine is registered, no text is produced, and
`/api/status` returns a `ml.hint` that the UI shows ("No trained ML models
found…"). That is deliberate: the app never fabricates a reading.

## Retraining

Re-running the training script overwrites these files (joblib, `compress=3`).
Keep the dataset and the manifest with the submission so the reported numbers
can be reproduced. Do not edit `manifest.json` by hand.
