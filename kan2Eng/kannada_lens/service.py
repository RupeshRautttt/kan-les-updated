import importlib.util
import os
import threading
import time

import cv2
import numpy as np

from config import (
    DEVICE,
    LIVE_IMAGE_SIDE,
    MAX_IMAGE_SIDE,
    MIN_CONFIDENCE,
    ML_MODELS_DIR,
    OCR_MAX_TOKENS,
    OCR_MODEL,
    TESSDATA_DIR,
    TRANSLATION_MODEL,
)
from .huggingface import model_directory, token_is_configured
from .ml_recognition import MLRecognitionEngine, discover_models
from .ocr import EasyOCREngine, IndicOCREngine, TesseractEngine
from .preprocess import prepare_image
from .translator import build_translator
from .types import TextLine

# Files IndicOCR needs: its Python pipeline, both weight sets and schemas.
OCR_FILES = [
    "*.py",
    "*.json",
    "*.jinja",
    "schemas/*",
    "weights/layout/*",
    "weights/ocr/*",
]
# Traditional ML is the primary path; the pretrained engines stay as baselines.
ENGINE_ORDER = (
    "ml-svm", "ml-knn", "ml-rf",
    "ml-svm-pca", "ml-knn-pca", "ml-rf-pca",
    "indicocr", "tesseract", "easyocr",
)


class VisionService:
    """Loads models in the background and serves one recognition request at a time."""

    def __init__(self) -> None:
        self.engines = {}
        self.engine_errors = {}
        self.state = "loading"
        self.warm = True
        self.lock = threading.Lock()
        self.inference_lock = threading.Lock()
        self.translator = build_translator(TRANSLATION_MODEL)

        # Saved classifiers are small and load synchronously, so the ML engine is
        # usable immediately instead of waiting for the 1.9 GB baseline weights.
        self.ml = discover_models(ML_MODELS_DIR)
        self._load_ml_engines()
        if self.engines:
            self.state = "ready"

        if os.getenv("KANNADA_LENS_SKIP_WARMUP") == "1":
            # Tests provide their own engines; loading 2 GB of weights is not part of them.
            self.warm = False
            return
        threading.Thread(target=self._warm_engines, daemon=True, name="ocr-loader").start()
        threading.Thread(target=self.translator.load, daemon=True, name="translator-loader").start()

    # -- loading ----------------------------------------------------------- #

    def _load_ml_engines(self) -> None:
        for engine_name, path in self.ml.available.items():
            self._try_engine(
                engine_name,
                lambda name=engine_name, model=path: MLRecognitionEngine(
                    name, model, self.ml.label_map
                ),
            )
        # Each classifier stays independent: the user picks SVM, KNN or Random
        # Forest in the Model list, and Compare runs all of them on one page.

    def _warm_engines(self) -> None:
        # Tesseract first: it needs no download, so the app is usable while the
        # handwriting weights are still being fetched.
        self._try_engine("tesseract", lambda: TesseractEngine(TESSDATA_DIR, MIN_CONFIDENCE))
        if importlib.util.find_spec("easyocr") is not None:
            self._try_engine("easyocr", lambda: EasyOCREngine(MIN_CONFIDENCE))
        self._try_engine(
            "indicocr",
            lambda: IndicOCREngine(model_directory(OCR_MODEL, OCR_FILES), DEVICE, OCR_MAX_TOKENS),
            # Windows Application Control / an antivirus scan can transiently block
            # torch's DLLs on first load. One retry keeps the handwriting engine
            # from silently dropping out and leaving Tesseract as the only option.
            attempts=2,
        )
        with self.lock:
            self.warm = False
            if not self.engines:
                self.state = "error"

    def _try_engine(self, key: str, factory, attempts: int = 1) -> None:
        for attempt in range(attempts):
            try:
                engine = factory()
            except Exception as exc:  # noqa: BLE001 - surfaced through /api/status
                with self.lock:
                    self.engine_errors[key] = str(exc)
                if attempt + 1 < attempts:
                    time.sleep(1.5)
                continue
            with self.lock:
                self.engines[engine.name] = engine
                self.engine_errors.pop(engine.name, None)
                self.state = "ready"
            return

    # -- state ------------------------------------------------------------- #

    def engine_order(self) -> tuple[str, ...]:
        preferred = os.getenv("KANNADA_LENS_DEFAULT_ENGINE", "").strip()
        if preferred in ENGINE_ORDER:
            return (preferred,) + tuple(name for name in ENGINE_ORDER if name != preferred)
        return ENGINE_ORDER

    def engine_list(self) -> list[dict]:
        return [
            {
                "id": name,
                "label": self.engines[name].label or name.title(),
                "confidence": self.engines[name].confidence_available,
                "family": "ml" if name.startswith("ml") else name,
            }
            for name in self.engine_order()
            if name in self.engines
        ]

    def default_engine(self) -> str | None:
        for name in self.engine_order():
            if name in self.engines:
                return name
        return None

    def status(self) -> dict:
        translator_state = "loading"
        if self.translator.ready.is_set():
            translator_state = "error" if self.translator.error else "ready"
        return {
            "state": self.state,
            "engines": self.engine_list(),
            "pending": [name for name in ENGINE_ORDER if name not in self.engines],
            "warming": self.warm,
            "engine_errors": self.engine_errors,
            "default_engine": self.default_engine(),
            "ml": self.ml.to_dict(),
            "translator": {
                "state": translator_state,
                "error": self.translator.error,
                "name": self.translator.model_name,
                "provides": getattr(self.translator, "provides", "NLLB-200"),
            },
            "huggingface_token_configured": token_is_configured(),
            "models": {"ocr": OCR_MODEL, "translation": TRANSLATION_MODEL},
        }

    # -- inference --------------------------------------------------------- #

    def process(self, payload: bytes, engine_name: str, contrast: bool, live: bool) -> dict:
        if self.state == "loading":
            raise RuntimeError("The recognition models are still warming up. Try again in a moment.")
        if self.state == "error":
            detail = "; ".join(f"{name}: {error}" for name, error in self.engine_errors.items())
            raise RuntimeError(f"No OCR engine is available. {detail or 'See /api/status.'}")

        engine_name = engine_name if engine_name in self.engines else self.default_engine()
        if engine_name is None:
            raise RuntimeError("No OCR engine is available.")
        engine = self.engines[engine_name]

        image = self._decode(payload)
        processed, scale = prepare_image(image, LIVE_IMAGE_SIDE if live else MAX_IMAGE_SIDE, contrast)
        with self.inference_lock:
            result = engine.recognize(processed)

        translation_error = None
        try:
            translations, translation_ms = self.translator.translate([line.text for line in result.lines])
        except RuntimeError as exc:
            # OCR stays useful while the translation model is still downloading
            # or when an optional dependency is missing.
            translations = [""] * len(result.lines)
            translation_ms = 0
            translation_error = str(exc)

        lines = [
            TextLine(
                line.text,
                tuple(round(value / scale) for value in line.box),
                line.confidence,
                translated,
                line.label,
            ).to_dict()
            for line, translated in zip(result.lines, translations)
        ]
        height, width = image.shape[:2]
        return {
            "lines": lines,
            "width": width,
            "height": height,
            "engine": engine_name,
            "engine_label": engine.label or engine_name.title(),
            "has_confidence": engine.confidence_available,
            "ocr_ms": result.elapsed_ms,
            "translation_ms": translation_ms,
            "translation_error": translation_error,
        }

    def compare(self, payload: bytes, engine_names: list[str] | None = None) -> dict:
        """Run several engines on one image and return their raw readings.

        Used by the "Compare" action: it separates ML output from IndicOCR and
        Tesseract output without translating, so the comparison is about the
        recognizers themselves.
        """
        image = self._decode(payload)
        processed, _scale = prepare_image(image, MAX_IMAGE_SIDE, False)
        wanted = engine_names or [name for name in self.engine_order() if name in self.engines]
        selected = [name for name in wanted if name in self.engines]
        if not selected:
            raise RuntimeError(
                f"No engines available to compare. {self.ml.to_dict()['hint']}".strip()
            )

        readings = []
        for name in selected:
            engine = self.engines[name]
            started = time.perf_counter()
            try:
                with self.inference_lock:
                    result = engine.recognize(processed)
                scores = [line.confidence for line in result.lines if line.confidence]
                readings.append(
                    {
                        "engine": name,
                        "label": engine.label or name.title(),
                        "family": "ml" if name.startswith("ml") else name,
                        "text": "\n".join(line.text for line in result.lines),
                        "passages": len(result.lines),
                        "confidence": round(sum(scores) / len(scores), 1) if scores else None,
                        "ocr_ms": result.elapsed_ms,
                        "error": None,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - one engine must not sink the comparison
                readings.append(
                    {
                        "engine": name,
                        "label": engine.label or name.title(),
                        "family": "ml" if name.startswith("ml") else name,
                        "text": "",
                        "passages": 0,
                        "confidence": None,
                        "ocr_ms": round((time.perf_counter() - started) * 1000),
                        "error": str(exc),
                    }
                )

        height, width = image.shape[:2]
        return {"width": width, "height": height, "engines": readings}

    def _decode(self, payload: bytes) -> np.ndarray:
        array = np.frombuffer(payload, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("The uploaded file is not a valid image.")
        return image
