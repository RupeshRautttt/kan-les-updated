from pathlib import Path
import os

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
# .env next to app.py holds HF_TOKEN. It is gitignored and never served.
load_dotenv(BASE_DIR / ".env")

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_IMAGE_SIDE = 2400
LIVE_IMAGE_SIDE = 1280
MIN_CONFIDENCE = 35.0
MAX_HORIZONTAL_GAP_RATIO = 2.5

# Handwriting-first page model: printed and handwritten Indic text, 22 languages.
OCR_MODEL = os.getenv("KANNADA_LENS_OCR_MODEL", "bodhan-ai/indic-ocr")
# IndicTrans2 200M as an INT8 ONNX bundle: MIT, ungated, 258 MB, no torch.
# Set KANNADA_LENS_MT_MODEL to a facebook/nllb-* name to use the NLLB adapter.
TRANSLATION_MODEL = os.getenv(
    "KANNADA_LENS_MT_MODEL", "hari31416/indictrans2-indic-en-dist-200M-ONNX-int8"
)
OCR_MAX_TOKENS = int(os.getenv("KANNADA_LENS_MAX_TOKENS", "1024"))
DEVICE = os.getenv("KANNADA_LENS_DEVICE", "cpu")
TESSDATA_DIR = BASE_DIR / "tessdata"

# Saved traditional-ML classifiers (HOG + SVM / KNN / Random Forest).
# Produced by scripts/train_ml_models.py; never trained at application startup.
ML_MODELS_DIR = Path(os.getenv("KANNADA_LENS_ML_MODELS", BASE_DIR / "models"))
