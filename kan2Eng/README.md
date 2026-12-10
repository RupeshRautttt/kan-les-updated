# Kannada Lens

Read **Kannada handwriting** from a photo, translate it to English and show both
side by side. The recognizer is a **traditional machine-learning pipeline** —
OpenCV segmentation, HOG features and scikit-learn classifiers — not a deep
network.

| Role | Component | Why |
| --- | --- | --- |
| **Primary recognition** | OpenCV → HOG → **SVM**, with **KNN** and **Random Forest** as independent comparisons (scikit-learn) | The project's ML contribution; the classifiers are trained by `scripts/train_ml_models.py` |
| **Translation** | [IndicTrans2 200M](https://huggingface.co/hari31416/indictrans2-indic-en-dist-200M-ONNX-int8) INT8 ONNX | Pretrained supporting model; 258 MB, MIT, no torch |
| Optional baseline | [IndicOCR](https://huggingface.co/bodhan-ai/indic-ocr) (Bodhan AI / AI4Bharat) | Pretrained 1.9 GB page model, kept only for comparison |
| Optional baseline | Tesseract 5 with `tessdata_best` | Fast printed text; cannot read cursive Kannada |

Recognition defaults to ML **once models are trained**. Without a labelled
dataset the app says so instead of predicting anything: see `DATASET.md`.

## Traditional ML pipeline

```
image → OpenCV (grayscale, denoise, illumination flattening, adaptive threshold)
      → segmentation (lines, glyph cells that keep vowel signs, words)
      → HOG (stroke direction, edges, gradient distribution)
      → SVM / KNN / Random Forest, three independent classifiers  (optional PCA)
      → Kannada text → IndicTrans2 → English
```

| File | Purpose |
| --- | --- |
| `kannada_lens/segmentation.py` | Binarisation, line/glyph/word grouping |
| `kannada_lens/feature_extraction.py` | Glyph normalisation and the HOG descriptor |
| `kannada_lens/dataset_loader.py` | Folder-per-class and CSV+writer dataset layouts |
| `kannada_lens/model_training.py` | Split, train, evaluate, save (joblib) |
| `kannada_lens/model_evaluation.py` | Accuracy, precision, recall, F1, confusion matrix, timings |
| `kannada_lens/ml_recognition.py` | OCR adapter that runs a saved classifier |
| `scripts/train_ml_models.py` | Training CLI |
| `evaluation/compare_models.py`, `evaluation/generate_graphs.py` | Experiment table, CSVs and Matplotlib graphs |

```bash
# train (needs data/ — see DATASET.md)
.venv/Scripts/python.exe scripts/train_ml_models.py --dataset data/kannada-chars
# full comparison + graphs
.venv/Scripts/python.exe -m evaluation.compare_models --dataset data/kannada-chars
```

## 1. Put your Hugging Face token in `.env`

Create a file named `.env` next to `app.py`:

```ini
HF_TOKEN=hf_your_token_here
```

`.env` is in `.gitignore` and is never served to the browser. `config.py` loads it
with `python-dotenv`, and every model download and loader call receives the token
explicitly. `/api/status` only reports whether a token is configured — never its value.

The token needs access to `bodhan-ai/indic-ocr`. That repository is gated, so open
its model page while signed in with the same account and accept the licence once.

> The token pasted into a chat is public from that moment. Rotate it at
> <https://huggingface.co/settings/tokens> once you are done setting things up.

## 2. Install (Python 3.11)

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch==2.14.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Tesseract 5 must be installed for the printed-text engine. On Windows the app
finds `C:\Program Files\Tesseract-OCR\tesseract.exe` automatically; otherwise set
`TESSERACT_CMD`. The Kannada and English `tessdata_best` files are already in
`tessdata/`.

## 3. Download the models

```bash
python scripts/fetch_models.py
```

Files land in the Hugging Face cache (`~/.cache/huggingface/hub`), not in the repo.
`HF_HUB_ENABLE_HF_TRANSFER=1` makes the 1.9 GB download several times faster.
The app also downloads on first run, in a background thread, and serves printed
OCR with Tesseract while the handwriting weights arrive.

## 4. Run

```bash
python app.py
```

Open <http://127.0.0.1:5000>. The status pill in the header shows when the
handwriting model has finished warming up.

## Model dropdown: ML and baselines side by side

Each trained classifier is its own engine in the Model list (`SVM · HOG`,
`KNN · HOG`, `Random Forest · HOG`, plus `+ PCA` variants). Pick one and only
that classifier reads the page; **Compare** runs all of them on the same image.
The ML entries come ahead of
`IndicOCR · handwriting + print` and `Tesseract 5 · printed text`. A **Compare**
button runs every available engine on the same page and shows the raw readings
with their timings, which is what the comparison section of the report should
quote.

## Running on WSL (Linux)

The app runs unchanged on WSL2, which avoids the Windows code-signing policy that
blocks a few optional native DLLs. `sudo` is not required: `uv` installs its own
Python.

```bash
# one-time, inside WSL
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.12
uv venv --python 3.12 ~/.venvs/kannada-lens
uv pip install --python ~/.venvs/kannada-lens/bin/python \
  torch==2.14.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python ~/.venvs/kannada-lens/bin/python \
  flask python-dotenv opencv-python-headless numpy pillow pytesseract \
  "transformers>=5.7" accelerate huggingface-hub hf_xet onnxruntime tokenizers \
  indic-transliteration pytest
```

Run it from WSL, reusing the model cache that already exists on the Windows side:

```bash
cd /mnt/c/Users/Acer/Downloads/kannada-lens-flask
export HF_HOME=/mnt/c/Users/Acer/.cache/huggingface
~/.venvs/kannada-lens/bin/python app.py
```

Then open <http://127.0.0.1:5000> on Windows; WSL2 forwards localhost.

Notes for WSL:

- Default WSL memory is half of Windows RAM. The handwriting model peaks around
  2.6 GB, so on this 8 GB machine WSL reports 3.8 GB and it works, but it is
  tight. To give it more, add `memory=6GB` under `[wsl2]` in `C:\Users\<you>\.wslconfig`
  and run `wsl --shutdown`.
- Tesseract is not installed inside WSL by default, so only IndicOCR is listed as
  an engine there. `sudo apt install tesseract-ocr` adds the printed-text engine
  (the `tessdata/` files are already in the repo).
- CPU inference of the 0.8B recognizer is slow (~40 s for a single word, several
  minutes for a full handwritten page). That is a model constraint, not a bug.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/status` | engine list, model names, warm-up state, token configured |
| POST | `/api/process` | multipart `image`, plus `engine`, `contrast`, `live` |

`/api/process` returns:

```json
{
  "lines": [{"text": "ಬೆಂಗಳೂರು", "box": [x, y, w, h], "confidence": 0,
             "translation": "Bangalore", "label": "text"}],
  "width": 1280, "height": 960,
  "engine": "indicocr", "engine_label": "IndicOCR · handwriting + print",
  "has_confidence": false,
  "ocr_ms": 4200, "translation_ms": 480,
  "translation_error": null
}
```

Uploads are decoded in memory. IndicOCR reads from a temporary file in the system
temp folder, which is deleted before the response returns.

## Speed on CPU

Measured on this machine (CPU only):

- Translation: ~0.5 s for a page of short passages (IndicTrans2 INT8 ONNX).
- Printed OCR (Tesseract): ~0.4 s per page.
- Handwriting (IndicOCR, 0.8B): seconds per text block, so a full page takes
  noticeably longer than printed text. Live camera mode is usable for printed
  signs; use Upload for handwriting.

## Configuration

| Variable | Default |
| --- | --- |
| `KANNADA_LENS_OCR_MODEL` | `bodhan-ai/indic-ocr` |
| `KANNADA_LENS_MT_MODEL` | `hari31416/indictrans2-indic-en-dist-200M-ONNX-int8` |
| `KANNADA_LENS_MAX_TOKENS` | `1024` |
| `KANNADA_LENS_DEVICE` | `cpu` |
| `HF_TOKEN` | — required |

Set `KANNADA_LENS_MT_MODEL=facebook/nllb-200-distilled-600M` to use the NLLB
adapter instead (`pip install sentencepiece protobuf`), or an
`ai4bharat/indictrans2-*` name with `IndicTransToolkit` installed.

## Tests

```bash
pytest -q
```

The suite covers the Kannada filter, geometric word merging, token handling, the
multipart and compare endpoints, exact OCR of the printed fixtures, and the ML
pipeline end to end: glyph normalisation, HOG shape, segmentation of marks and
neighbouring glyphs, dataset loading (folder and CSV layouts), writer-grouped
splitting, training every classifier variant, joblib persistence and ML inference.

## Troubleshooting

- **`Access to bodhan-ai/indic-ocr was refused`** — the token is valid but has not
  been granted the gated model. Accept the licence on the model page.
- **`HF_TOKEN is missing`** — `.env` must sit next to `app.py`.
- **`Could not import torch` / blocked DLL** — install torch and torchvision from
  the PyTorch CPU index as shown above, in the project venv.
- **Tesseract not found** — install it or set `TESSERACT_CMD`.
- **No text found** — use a sharper, closer photo; turn on “Lift contrast” for
  faint pencil.
- **Slow first request** — the models are still loading; watch the status pill.
