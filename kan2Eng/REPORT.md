# Report-ready summary

## Contribution split

**Primary component — traditional machine learning.** Handwritten Kannada is
recognised by an OpenCV → HOG → scikit-learn pipeline. Three classifiers are
trained and compared on the same data and split: Support Vector Machine,
K-Nearest Neighbours and Random Forest; each is also evaluated with PCA
dimensionality reduction. This is the project's own model contribution.

**Supporting component — pretrained translation.** IndicTrans2 200M (INT8 ONNX)
translates recognised Kannada into English. It is a fixed, external model, not a
contribution of this project.

**Optional baselines — pretrained OCR.** IndicOCR (Bodhan/AI4Bharat) and
Tesseract 5 remain selectable for comparison. They are not the primary method
and are never described as the ML contribution.

## Traditional ML method

1. **Preprocessing** (`kannada_lens/segmentation.py`): grayscale → median and
   bilateral denoising → illumination flattening by background division →
   adaptive Gaussian threshold → 1-pixel closing. Hard global thresholding is
   avoided because it erodes vowel signs.
2. **Segmentation**: connected components are grouped into text lines by
   vertical overlap, then into glyph cells by horizontal overlap, so a vowel sign
   above/below its base stays attached. Gaps wider than about one glyph height
   become word breaks. This is a geometric heuristic, not a Unicode shaper; the
   limitation is documented in `DATASET.md`.
3. **Features** (`kannada_lens/feature_extraction.py`): each cell is normalised
   to a 64×64 ink mask (aspect preserved, centred) and described by a HOG
   descriptor computed in NumPy/OpenCV: 8×8 cells, 9 orientation bins, 2×2
   blocks with L2-Hys normalisation → 1,764 features. HOG encodes stroke
   direction, edge structure and gradient distribution.
4. **Classifiers** (`kannada_lens/model_training.py`): SVM (RBF, `C=10`), KNN
   (`k=3`, distance-weighted) and Random Forest (200 trees), each with and
   without PCA (≤128 components, fitted inside the pipeline so it only sees the
   training split). All three are independent recognizers on the same HOG
   features: the SVM is the primary one, KNN and Random Forest are the
   comparison. Each has its own entry in the Model list, so one page can be read
   by each classifier and the readings compared.
5. **Evaluation** (`kannada_lens/model_evaluation.py`,
   `evaluation/compare_models.py`): accuracy, macro/weighted precision, recall
   and F1, per-class scores, confusion matrix, training time and prediction time
   per glyph. With writer ids the split is grouped by writer; otherwise it is
   stratified by class and the report must say so. Matplotlib figures are
   written to `evaluation/results/`.
6. **Serving** (`kannada_lens/ml_recognition.py`): saved joblib pipelines are
   loaded at startup (never retrained), registered ahead of IndicOCR and
   Tesseract, and used by `/api/process`; `/api/compare` runs every available
   engine on one image for side-by-side readings.

No accuracy value is claimed in this report until the training command is run
on a real labelled dataset; the manifest it writes is the only source of those
numbers.

## Architecture
The client is a responsive HTML/CSS/JavaScript workspace; the server is threaded
Flask. The browser uploads or captures one page at a time. OpenCV decodes and
preprocesses it in memory, then a recognizer runs behind a common adapter
interface. By default that is the traditional-ML engine (HOG features +
SVM/KNN/Random Forest); **IndicOCR** (Bodhan AI / AI4Bharat) and **Tesseract 5**
remain available as optional baselines. IndicOCR is a two-stage pretrained
model: an RT-DETR layout detector produces reading-ordered text blocks, and a
0.8B Qwen-VL-based recognizer transcribes each block crop.

Recognised text is translated by **IndicTrans2 200M** (INT8 ONNX, MIT). Because
IndicTrans2 uses a Devanagari-unified vocabulary, Kannada is transliterated to
Devanagari before tokenisation (`indic-transliteration`, pure Python), and
translation runs as a greedy ONNX encoder/decoder loop with key/value caching.
Coordinates come back in original image space, so the browser can draw boxes and
English labels after any display scaling.

## Algorithms and engineering decisions
- Images are downscaled to a bounded side (a lower bound for live frames); CLAHE
  is optional because it amplifies camera noise. Hard binarisation is deliberately
  avoided, since it destroys Kannada vowel signs and conjuncts.
- IndicOCR blocks are filtered to those containing Kannada unless the page has no
  Kannada at all, in which case every transcribed block is kept.
- Tesseract runs `kan+eng`, LSTM mode, sparse-text PSM 11; words are merged when
  vertical overlap exceeds half the smaller height and the gap is modest.
  `TESSDATA_PREFIX` is set instead of `--tessdata-dir` because pytesseract passes
  config strings through `shlex` and mangles quoted Windows paths.
- Translation is line-aware: each passage is split on newlines, segments are
  translated individually and rejoined, and results are cached so repeated live
  text is free.
- Models load in background threads. The service becomes available as soon as one
  engine exists, so printed OCR works while the 1.9 GB handwriting weights are
  still downloading; `/api/status` exposes `pending` and `warming`.

## Metrics and experiment
Character Error Rate and Word Error Rate are edit distance over reference
character/word counts (lower is better). sacreBLEU BLEU and chrF measure English
translation quality (higher is better). Compare engines on identical images with
preprocessing off/on, run translation both on OCR output and on perfect reference
Kannada to separate recognition error from translation error, and report mean,
median and failure counts by degradation type. Generate shaped synthetic samples
with Noto Sans Kannada and libraqm (rotation, blur, Gaussian noise, JPEG
compression), then add 50–100 personally captured real photos; synthetic-only
results are not representative. Handwriting must be evaluated separately — it is
a different model and a much harder task.

## Results
Do not invent values. Run `python -m evaluation.run_evaluation ...`, copy the
generated CSV values into a table, and include hardware, dataset size, engine
versions and confidence threshold. `TEST_RESULTS.md` holds only measurements that
were actually taken on this machine.
