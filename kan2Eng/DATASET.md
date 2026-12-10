# Dataset for the traditional-ML recognizer

The ML pipeline (segmentation → HOG → SVM / KNN / Random Forest) is implemented
and tested, but **no classifiers are trained in this repository**. Training needs
a labelled Kannada handwriting dataset, and none is bundled here: the repo only
ships three evaluation photos, which are far too few to train on.

Nothing in this project invents accuracy numbers. Until you supply data and run
the training command, the app shows that ML models are unavailable and keeps
IndicOCR/Tesseract as optional baselines.

## Supported layouts

### A. One folder per character (common Kaggle layout)

```
data/kannada-chars/
├── ಅ/
│   ├── 0001.png
│   └── 0002.png
├── ಕ/
│   ├── 0001.png
│   └── 0002.png
└── ಗ/
    └── ...
```

The folder name is the class label. If the names are Kannada characters, the
recognized text is Kannada directly. If they are ASCII aliases (`ka`, `kha`),
add `models/labels.json` so the app can render the script:

```json
{ "ka": "ಕ", "kha": "ಖ", "ga": "ಗ", "space": " " }
```

### B. CSV index with writer ids (required for a writer-independent split)

```
data/kannada-chars/
├── images/
│   ├── 0001.png
│   └── ...
└── labels.csv
```

```csv
image,label,writer
images/0001.png,ಅ,w01
images/0002.png,ಕ,w01
images/0003.png,ಅ,w02
```

`writer` is optional, but when it is present the trainer uses
`GroupShuffleSplit` so no writer appears in both training and test sets. Without
it, the split is stratified by class and the report must say that the same
writer may appear on both sides.

Images may be PNG/JPG/BMP/WebP/TIFF, colour or grayscale, any size. Each file is
converted to a 64×64 ink mask (aspect ratio preserved, centred) before HOG.

## Suitable public datasets

Verify licences yourself before submitting; several Kaggle datasets list
"License: Unknown".

| Dataset | Contents | Notes |
| --- | --- | --- |
| **Kannada Handwritten Characters** (Dhruvil Dave, Kaggle) | 16,425 images, 657 classes, 25 images/class | Derived from Chars74K; ships `kannada.csv` with image path + class. No writer ids. Good for the character classifier. |
| **Kannada Characters Dataset (493 classes)** (Kaggle, `ghyanbopanna`) | ~120 images/class, one folder per class | Folder layout matches option A directly. |
| **Handwritten Kannada Characters** (Kaggle, `sahilkumarjamwal`) | ~621 class folders, ~250 images each | Larger, but no data card; inspect labels before use. |
| **Handwritten Kannada Ottaksharas** (Kaggle, `sahilkumarjamwal`) | 34 classes of conjuncts (ottakshara), `label.csv` | Useful for the compound-character part of the alphabet. Apache-2.0 listed. |
| **Chars74K** (Kannada subset) | 657 classes × 25 handwritten characters | The classic academic benchmark behind several Kaggle mirrors; cite the original paper. |
| **IIIT-INDIC-HW-WORDS-Kannada** (IIIT Hyderabad, `ilocr.iiit.ac.in`) | 102,999 handwritten **word** images, 11 writers, train/val/test splits | Real writer metadata and word-level ground truth. Not isolated characters, so use it for page/word-level evaluation, not for training a 64×64 glyph classifier without cropping. |
| **Hebbi & Mamatha Kannada character dataset** | 130,981 samples, 85 classes (vowels, consonants, modifiers, ottaksharas), 500 writers | Described in *Comprehensive Dataset Building and Recognition of Isolated Handwritten Kannada Characters Using Machine Learning Models* (2023). Request access from the authors. |

Mix datasets only after checking that their label conventions agree (base
character vs. base+matra vs. conjunct). A classifier trained on inconsistent
labels will look wrong for reasons that are not the classifier's fault.

## Training

```bash
# folder-per-class layout
.venv/Scripts/python.exe scripts/train_ml_models.py --dataset data/kannada-chars

# CSV layout with writer ids (WSL: python scripts/train_ml_models.py ...)
.venv/Scripts/python.exe scripts/train_ml_models.py \
    --dataset data/kannada-chars --labels-csv data/kannada-chars/labels.csv
```

Useful flags: `--limit-per-class 50` for a quick experiment, `--no-pca` to skip
PCA variants, `--augment 2` to add shifted/rotated copies of the training glyphs
(default 2, `0` disables), `--test-size 0.2`, `--seed 0`.

The command prints the measured accuracy for all six variants and writes:

```
models/
├── svm_hog.joblib
├── knn_hog.joblib
├── random_forest_hog.joblib
├── svm_hog_pca.joblib
├── knn_hog_pca.joblib
├── random_forest_hog_pca.joblib
├── pca.joblib
├── classes.json
└── manifest.json
```

Restart Flask afterwards. ML engines are registered first, so they become the
default; IndicOCR/Tesseract remain selectable in the Model dropdown.

For the full experiment (CSV + JSON + graphs):

```bash
.venv/Scripts/python.exe -m evaluation.compare_models --dataset data/kannada-chars
```

Results land in `evaluation/results/` (`comparison.csv`, `comparison.json`,
`confusion_*.csv`, `accuracy.png`, `f1_macro.png`, `training_time.png`,
`prediction_time.png`, `pca_comparison.png`).

## What to provide before final training

1. The chosen dataset, downloaded and extracted under `data/` (git-ignored).
2. Its licence/citation for the report.
3. Writer ids if the dataset has them — this changes the split strategy, and the
   report must state which split was used.
4. `models/labels.json` if class names are ASCII aliases rather than Kannada
   characters.
5. A handful of **your own** handwriting photos (with transcriptions) for a
   real-world check; character-set accuracy does not transfer automatically to
   full-page handwriting.

## Known limitation: character cells vs. full pages

Segmentation merges components that overlap horizontally, which keeps vowel
signs attached to their base, but it cannot know every Unicode rule. Conjuncts
whose parts sit side-by-side, unusually wide marks, or touching handwriting can
produce a cell that does not equal one character. The classifier is only as good
as the match between the dataset's crops and these cells.

Report page-level results separately from isolated-character accuracy. If
page-level accuracy is poor, the honest conclusion is that segmentation is the
bottleneck — not that the classifiers failed.
