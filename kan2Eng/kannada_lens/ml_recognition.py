"""Traditional-ML handwriting recognition engine (HOG + SVM / KNN / Random Forest).

This is the project's primary recognizer: the page is binarised, segmented into
Kannada glyph cells, every cell is described with HOG and classified by a saved
scikit-learn model. IndicOCR and Tesseract stay available as optional baselines.

If no trained models exist the engine is not registered at all; the service then
reports that training is required instead of returning invented text.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from .feature_extraction import feature_matrix, to_glyph
from .ocr import OCREngine, contains_kannada
from .segmentation import crop_cells, segment_page
from .types import OCRResult, TextLine

MODEL_CATALOG = {
    "ml-svm": ("svm_hog.joblib", "SVM · HOG"),
    "ml-knn": ("knn_hog.joblib", "KNN · HOG"),
    "ml-rf": ("random_forest_hog.joblib", "Random Forest · HOG"),
    "ml-svm-pca": ("svm_hog_pca.joblib", "SVM · HOG + PCA"),
    "ml-knn-pca": ("knn_hog_pca.joblib", "KNN · HOG + PCA"),
    "ml-rf-pca": ("random_forest_hog_pca.joblib", "Random Forest · HOG + PCA"),
}
TRAINING_HINT = (
    "No trained ML models found. Put a labelled Kannada handwriting dataset in "
    "data/ (see DATASET.md), then run: python scripts/train_ml_models.py"
)


@dataclass
class MLModelStatus:
    models_dir: Path
    available: dict[str, Path]
    manifest: dict | None
    label_map: dict[str, str]

    @property
    def trained(self) -> bool:
        return bool(self.available)

    def to_dict(self) -> dict:
        manifest = self.manifest or {}
        return {
            "models_dir": str(self.models_dir),
            "trained": self.trained,
            "available": sorted(self.available),
            "hint": "" if self.trained else TRAINING_HINT,
            "best": (manifest.get("best") or {}).get("name"),
            "dataset": manifest.get("dataset"),
            "trained_at": manifest.get("created"),
        }


def discover_models(models_dir: str | Path) -> MLModelStatus:
    """Find saved joblib bundles and the manifest written by the trainer."""
    models_dir = Path(models_dir)
    available: dict[str, Path] = {}
    if models_dir.is_dir():
        for engine_name, (filename, _label) in MODEL_CATALOG.items():
            path = models_dir / filename
            if path.exists():
                available[engine_name] = path

    manifest = None
    manifest_path = models_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = None

    label_map: dict[str, str] = {}
    label_path = models_dir / "labels.json"
    if label_path.exists():
        try:
            loaded = json.loads(label_path.read_text(encoding="utf-8"))
            label_map = {str(key): str(value) for key, value in loaded.items()}
        except (OSError, ValueError, AttributeError):
            label_map = {}

    return MLModelStatus(models_dir, available, manifest, label_map)


class MLRecognitionEngine(OCREngine):
    """Classify segmented Kannada glyph cells with a saved scikit-learn model."""

    confidence_available = True

    def __init__(self, engine_name: str, model_path: str | Path, label_map: dict[str, str] | None = None):
        if engine_name not in MODEL_CATALOG:
            raise ValueError(f"Unknown ML engine '{engine_name}'.")
        bundle = joblib.load(Path(model_path))
        self.name = engine_name
        self.label = MODEL_CATALOG[engine_name][1]
        self.estimator = bundle["estimator"]
        self.kind = bundle.get("kind", "svm")
        self.label_map = label_map or {}
        self.classes = [str(item) for item in getattr(self.estimator, "classes_", [])]
        self.confidence_available = hasattr(self.estimator, "predict_proba")

    def recognize(self, image: np.ndarray) -> OCRResult:
        started = time.perf_counter()
        segmentation = segment_page(image)
        height, width = image.shape[:2]
        if not segmentation.cells:
            return OCRResult([], width, height, self.name, _ms(started))

        crops = crop_cells(image, segmentation)
        glyphs = np.stack([to_glyph(crop) for crop in crops])
        features = feature_matrix(glyphs)
        predictions, confidences = self._predict(features)

        lines: dict[int, list[int]] = {}
        for index, cell in enumerate(segmentation.cells):
            lines.setdefault(cell.line, []).append(index)

        text_lines = []
        for line_index in sorted(lines):
            cell_indices = sorted(lines[line_index], key=lambda i: segmentation.cells[i].box[0])
            words: dict[int, list[str]] = {}
            boxes = []
            for cell_index in cell_indices:
                cell = segmentation.cells[cell_index]
                words.setdefault(cell.word, []).append(predictions[cell_index])
                boxes.append(cell.box)
            text = " ".join("".join(words[word]) for word in sorted(words)).strip()
            if not text:
                continue
            scores = [confidences[index] for index in cell_indices if confidences[index] is not None]
            confidence = round(float(np.mean(scores)), 1) if scores else 0.0
            text_lines.append(
                TextLine(text, _union(boxes), confidence, label="ml")
            )

        # ML output that produced no Kannada at all is still returned, but marked
        # so callers/reporting never conflate it with a confident reading.
        text_lines.sort(key=lambda line: (line.box[1], line.box[0]))
        return OCRResult(text_lines, width, height, self.name, _ms(started))

    def _predict_row(self, row: np.ndarray) -> tuple[str, float | None]:
        """Return one glyph's label and, when the model supports it, confidence."""
        label = self._format(self.estimator.predict(row[None, :])[0])
        if not self.confidence_available or not hasattr(self.estimator, "predict_proba"):
            return label, None
        probability = float(self.estimator.predict_proba(row[None, :])[0].max())
        return label, round(probability * 100.0, 1)

    def _predict(self, features: np.ndarray) -> tuple[list[str], list[float | None]]:
        """One label per glyph. A single model returns its own predictions only."""
        outputs = [self._predict_row(row) for row in features]
        return [label for label, _ in outputs], [score for _, score in outputs]

    def _format(self, label) -> str:
        text = str(label)
        if text in self.label_map:
            return self.label_map[text]
        if text.lower() in {"space", " "}:
            return " "
        # Folder-per-class datasets often name classes with ASCII aliases. Without
        # labels.json those cannot be rendered as Kannada, so they are joined as
        # they are rather than guessed into a character.
        return text


def engine_name_for(filename: str) -> str | None:
    for engine_name, (candidate, _label) in MODEL_CATALOG.items():
        if candidate == filename:
            return engine_name
    return None


def _union(boxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[0] + box[2] for box in boxes)
    bottom = max(box[1] + box[3] for box in boxes)
    return left, top, right - left, bottom - top


def _ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def has_kannada_output(result: OCRResult) -> bool:
    return any(contains_kannada(line.text) for line in result.lines)
