# Verified results

Runtime used for these numbers: **WSL2 Ubuntu**, Python 3.12.16 in
`~/.venvs/kannada-lens`, torch 2.14.0+cpu, transformers 5.25.0,
onnxruntime 1.32.0, Flask 3.1, models loaded from `HF_HOME=/mnt/c/Users/Acer/.cache/huggingface`.
WSL reports 3.8 GB RAM; the recognizer peaks at 2.6 GB.
(Windows also works: Python 3.11 venv in the project, Tesseract 5.5.3 installed locally.)

## Automated tests

```
pytest -q  →  9 passed
```

Kannada script filtering, geometric word-to-line merging, HF token forwarding, the
multipart `/api/process` contract, and exact OCR of the printed fixtures
(`clear-word.png` → `ಕನ್ನಡ`; `printed-poem.jpg` → the six printed lines).

## Handwriting OCR — IndicOCR (CPU)

`tests/fixtures/handwriting.jpg` is a real four-stanza handwritten page on ruled
paper, the fixture Tesseract fails on.

| Run | Time | Output |
| --- | --- | --- |
| Layout stage only | 6.2 s | 6 blocks: title + 4 stanzas + header, boxes on the stanzas |
| Full page, Windows CPU | 264 s | 5 passages transcribed |
| Full page, WSL CPU | 165 s | 5 passages transcribed |
| Single printed word (`clear-word.png`), WSL | 39 s | `ಕನ್ನಡ` — exact |

Transcription of stanza 2 as returned by the API:

```
ಮಾತ್ಮಾ ಏಕ ಸೂರ್ಯಕ ದಶಯಾ
ವಿಶಂ ತುಮಕಾ ಪುಣ್ಯಾ
ಬಂಯ ಬಂಯ ಪಳಯರಂ, ಮಳನಾ ಚಲ್ಲಿ
ಮಾತ್ಮಾ ಆಯಾ ರಣ್ಯಾ.
```

This is imperfect Kannada — the handwriting is genuinely hard — but it is script-
and line-correct, where Tesseract returned Latin/Kannada mixed noise with 41–68%
mean confidence. Names and uncommon words drift; that is the model's current
accuracy on this input, reported as measured.

## Kannada → English — IndicTrans2 200M INT8 ONNX

| Kannada | English |
| --- | --- |
| ಬೆಂಗಳೂರು ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ. | Bangalore is the capital of Karnataka. |
| ದಯವಿಟ್ಟು ಬಾಗಿಲು ಮುಚ್ಚಿ. | Please close the door. |
| ನಮಸ್ಕಾರ, ಹೇಗಿದ್ದೀರಿ? | Hello, how are you? |
| ಇಲ್ಲಿ ವಾಹನ ನಿಲುಗಡೆ ಮಾಡಬೇಡಿ. | Don't park your car here. |
| ಶುದ್ಧ ಕುಡಿಯುವ ನೀರು ಲಭ್ಯವಿದೆ. | Clean drinking water is available. |

Five passages: 783 ms total; model load 4.2 s; no GPU. Translating the five
handwriting passages above: 2.95 s.

## End-to-end HTTP checks

| Request | Result |
| --- | --- |
| `clear-word.png` via `/api/process` (WSL) | `ಕನ್ನಡ` → `Kannada`, OCR 39.1 s, MT 0.95 s |
| `handwriting.jpg` via `/api/process` (WSL) | 5 passages, OCR 164.5 s, MT 3.0 s, no translation error |

The UI was opened at 1440×900 and at 430×900 (no horizontal overflow,
`scrollWidth == clientWidth`), and a rendered result page was inspected: boxes
align with the printed lines, hovering a passage highlights its box.

## Traditional ML pipeline

Environment: Windows, Python 3.11.9 in the repaired project `.venv`, scikit-learn
1.9.1, joblib 1.6.0, matplotlib 3.11.2, OpenCV 5.1.0, NumPy 2.4.6.

```
pytest -q  →  24 passed
```

The 15 new tests cover glyph normalisation (both ink polarities), HOG dimension
(1,764) and orientation sensitivity, binarisation, segmentation keeping a mark
attached to its base, separating neighbouring glyphs, line/word grouping,
dataset loading for both layouts (including Kannada-named class folders on
Windows), writer-grouped splitting, training every classifier variant, joblib
persistence, ML inference and the `/api/compare` contract.

A throwaway integration run trained on synthetic **shapes** (deleted afterwards;
not Kannada data) confirmed the plumbing only: `/api/status` reported
`ml.trained: true` with `ml-svm`, `ml-knn`, `ml-rf` and default `ml-svm`;
`/api/compare` returned all three readings; `/api/process` with `ml-knn`
returned one text line. Those synthetic accuracies are not project results and
are deliberately not quoted here.

## Not yet measured

Traditional-ML accuracy, precision, recall, F1 and the PCA comparison require a
labelled Kannada handwriting dataset. None is bundled, so no classifier has been
trained on real data and no ML metric is claimed. Run
`python scripts/train_ml_models.py --dataset <folder>` (see `DATASET.md`); the
manifest it writes contains the only valid numbers for the report.

Accuracy metrics (CER/WER/BLEU) on a labelled set — see `evaluation/`. No numbers
are claimed there until that is run.

## Handwriting end-to-end check (2026-12-08)

`/api/status` with no environment overrides: `state: ready`, `engines:
[indicocr, tesseract]`, `default_engine: indicocr`, `engine_errors: {}`,
`translator: ready`, `ml.trained: false`.

`POST /api/process` with `engine=indicocr` on a 1065x1455 crop of a handwritten
Kannada page (the only copy available — a screenshot, not the original photo)
returned HTTP 200 in **386 s** on this 8 GB CPU machine (`ocr_ms: 384309`,
`translation_ms: 2002`, `translation_error: null`). It returned both stanzas as
two blocks, keeping the `||` verse endings:

```
ಸಮರದಿಂ ಪೆಟ್ಟುಗಳ ಮರದುರಳ್ಳಿ ಪಡೆಯುತ್ತ
ಕಮರುತ್ತ ಕಂದುತ್ತ ಕಲಹದಿಂದ |
ಕಮಿಸುತ್ತ ಗುಣಪಡಿಸೆ ಗಾಯಾಳುಗಳಿಗುಂಟು
ತಮವ ನೀಗುವ ಬದುಕಿನಾಚೆಯರಿವು ||
```

```
ಕಣದಷ್ಟೆ ಮಾಳ್ವಾಟು ನಮ್ಮಿಂದಲಾಗುತ್ತಿರೆ
ಚಣಚಣರು ಬೆಲೆಯಿರುವುದೇನ್ನುತಿಹೆವು |
ದಣಿವ ತರಿಸುವ ದುಡಿಮೆ ಫಲವೀಯುತಿದೆಯೆನುತ
ತಣಿವ ನಗೆಯೊಂದೆ ನಾವೆ ಬೀರುತಿಹವು ||
```

The same page through Tesseract 5 (`kan+eng`, `--oem 1 --psm 11`, also tried
with adaptive thresholding at psm 4/6/11) produced word salad such as
`ಸೆಮರದಿಂ ಸೆಟ್ಟುಗಳ್ಷೆ ಮರೆಯ ಜಿಡೆಯುತ್ತೆ`, so Tesseract is confirmed unusable for
cursive handwriting, as expected for a printed-text model. Translation of the
first stanza is faithful; the second stanza's English is partly wrong
(`ಬೆಲೆಯಿರುವುದೇನ್ನುತಿಹೆವು` → "The price of chickpeas is high"), which is an
IndicTrans2 quality limit on this input, not an OCR failure.

No accuracy figure is claimed: there is no reference transcription of this page,
so this is a qualitative correctness check, not CER/WER.
