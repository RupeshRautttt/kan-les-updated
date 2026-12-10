"""Tests for the traditional-ML pipeline.

The small images in these tests are generated on the fly purely to exercise code
paths (shapes, not handwriting). They are not a training dataset and no accuracy
figure from them says anything about real Kannada recognition.
"""
import os

os.environ.setdefault("KANNADA_LENS_SKIP_WARMUP", "1")

from pathlib import Path

import cv2
import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")

from kannada_lens.dataset_loader import DatasetError, load_dataset  # noqa: E402
from kannada_lens.feature_extraction import (  # noqa: E402
    augment_glyphs,
    feature_matrix,
    hog_features,
    to_glyph,
)
from kannada_lens.ml_recognition import (  # noqa: E402
    MODEL_CATALOG,
    MLRecognitionEngine,
    discover_models,
    engine_name_for,
)
from kannada_lens.model_training import split_dataset, train_models  # noqa: E402
from kannada_lens.segmentation import binarize, segment_page  # noqa: E402


# -- helpers ------------------------------------------------------------- #

def shape_image(kind: str, size: int = 40, ink: int = 30) -> np.ndarray:
    """Return a synthetic glyph (a shape, not handwriting) on a white page."""
    image = np.full((size, size), 255, dtype=np.uint8)
    if kind == "vbar":
        cv2.line(image, (size // 2, 5), (size // 2, size - 5), ink, 4)
    elif kind == "hbar":
        cv2.line(image, (5, size // 2), (size - 5, size // 2), ink, 4)
    elif kind == "ring":
        cv2.circle(image, (size // 2, size // 2), size // 3, ink, 3)
    elif kind == "base":
        cv2.rectangle(image, (8, 10), (size - 8, size - 6), ink, 3)
    elif kind == "dot":
        cv2.circle(image, (size // 2, 7), 3, ink, -1)
    else:
        raise ValueError(kind)
    return image


def page_with_shapes() -> np.ndarray:
    """Two close glyphs, then a wide gap that should read as a word break."""
    page = np.full((120, 360), 255, dtype=np.uint8)
    cv2.rectangle(page, (20, 40), (50, 90), 20, 3)
    cv2.circle(page, (75, 65), 16, 20, 3)
    cv2.line(page, (260, 40), (295, 90), 20, 4)
    cv2.line(page, (310, 90), (345, 40), 20, 4)
    return page


def write_image(path: Path, image: np.ndarray) -> None:
    """Unicode-safe image write (cv2.imwrite cannot handle Kannada paths)."""
    ok, buffer = cv2.imencode(path.suffix or ".png", image)
    assert ok, f"could not encode {path}"
    buffer.tofile(str(path))


# -- preprocessing and features ----------------------------------------- #

def test_to_glyph_normalises_size_and_polarity():
    light_ink = shape_image("ring")
    dark_ink = cv2.bitwise_not(light_ink)
    first = to_glyph(light_ink)
    second = to_glyph(dark_ink)

    assert first.shape == (64, 64)
    assert first.dtype == np.uint8
    assert first.max() == 255
    # Both polarities must end up as the same ink-on-black representation.
    assert np.array_equal(first, second)


def test_hog_descriptor_shape_and_orientation_sensitivity():
    vertical = hog_features(to_glyph(shape_image("vbar")))
    horizontal = hog_features(to_glyph(shape_image("hbar")))

    assert vertical.ndim == 1
    assert vertical.shape == (1764,)
    assert vertical.dtype == np.float32
    assert np.isfinite(vertical).all()
    # Different stroke directions must produce different descriptors.
    assert not np.allclose(vertical, horizontal)


def test_feature_matrix_stacks_glyphs():
    glyphs = np.stack([to_glyph(shape_image(kind)) for kind in ("vbar", "hbar", "ring")])
    features = feature_matrix(glyphs)
    assert features.shape == (3, 1764)


def test_binarize_returns_ink_mask():
    mask = binarize(page_with_shapes())
    assert mask.shape == (120, 360)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})
    assert 0 < np.count_nonzero(mask) < mask.size


# -- segmentation -------------------------------------------------------- #

def test_segmentation_keeps_vowel_sign_attached_to_base():
    page = np.full((100, 100), 255, dtype=np.uint8)
    cv2.rectangle(page, (30, 45), (70, 85), 25, 3)   # base glyph
    cv2.circle(page, (50, 40), 5, 25, -1)            # mark directly above it

    segmentation = segment_page(page)
    assert len(segmentation.cells) == 1
    cell = segmentation.cells[0]
    assert cell.box[1] <= 45 and cell.box[1] + cell.box[3] >= 85


def test_segmentation_separates_neighbouring_characters():
    page = np.full((100, 200), 255, dtype=np.uint8)
    cv2.rectangle(page, (20, 30), (60, 85), 25, 3)
    cv2.rectangle(page, (120, 30), (160, 85), 25, 3)

    segmentation = segment_page(page)
    assert len(segmentation.cells) == 2
    assert segmentation.line_count == 1
    left, right = segmentation.cells
    assert left.box[0] < right.box[0]


def test_segmentation_reports_lines_and_words():
    segmentation = segment_page(page_with_shapes())
    assert segmentation.cells
    assert segmentation.line_count == 1
    assert len({cell.word for cell in segmentation.cells}) >= 2


# -- dataset loading ----------------------------------------------------- #

def make_dataset(root: Path, classes=("ಅ", "ಕ"), per_class: int = 4) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for label in classes:
        folder = root / label
        folder.mkdir(exist_ok=True)
        for index in range(per_class):
            image = shape_image(("vbar", "hbar", "ring")[index % 3])
            if index % 2:
                image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            write_image(folder / f"{index}.png", image)
    return root


def test_dataset_loader_reads_folder_layout(tmp_path):
    dataset = load_dataset(make_dataset(tmp_path / "data"))
    assert dataset.X.shape == (8, 64, 64)
    assert dataset.labels == ["ಅ", "ಕ"]
    assert dataset.per_class == {"ಅ": 4, "ಕ": 4}
    assert not dataset.has_writers
    assert dataset.summary()["samples"] == 8


def test_dataset_loader_reads_writer_csv(tmp_path):
    root = tmp_path / "data"
    image_dir = root / "images"
    image_dir.mkdir(parents=True)
    rows = []
    for index in range(6):
        name = f"img{index}.png"
        write_image(image_dir / name, shape_image("ring" if index % 2 else "vbar"))
        rows.append(f"images/{name},{'ಅ' if index % 2 else 'ಕ'},w{index % 2 + 1}")
    (root / "labels.csv").write_text("image,label,writer\n" + "\n".join(rows), encoding="utf-8")

    dataset = load_dataset(root)
    assert dataset.has_writers
    assert set(dataset.writers) == {"w1", "w2"}


def test_dataset_loader_explains_missing_folder(tmp_path):
    with pytest.raises(DatasetError) as error:
        load_dataset(tmp_path / "nope")
    assert "DATASET.md" in str(error.value)


# -- split, training, persistence --------------------------------------- #

def test_grouped_split_keeps_writers_apart():
    y = np.array(["ಅ"] * 4 + ["ಕ"] * 4 + ["ಗ"] * 4)
    writers = np.array(["w1"] * 4 + ["w2"] * 4 + ["w3"] * 4)
    train_index, test_index, strategy = split_dataset(y, writers, test_size=0.34, seed=0)

    assert strategy == "grouped by writer"
    assert not (set(writers[train_index]) & set(writers[test_index]))
    assert len(train_index) + len(test_index) == len(y)


def test_training_saves_models_and_manifest(tmp_path):
    dataset = load_dataset(make_dataset(tmp_path / "data", per_class=6))
    models_dir = tmp_path / "models"
    manifest = train_models(
        dataset, models_dir=models_dir, use_pca=True,
        svm_probabilities=False, write_manifest=True,
    )

    for name in ("svm_hog", "knn_hog", "random_forest_hog", "svm_hog_pca", "pca"):
        assert (models_dir / f"{name}.joblib").exists()

    assert (models_dir / "manifest.json").exists()
    assert (models_dir / "classes.json").exists()
    assert manifest["split"]["strategy"] == "stratified by class"
    assert manifest["features"]["dimensions"] == 1764
    assert 0.0 <= manifest["best"]["accuracy"] <= 1.0
    # Metrics must be real measurements for every trained variant.
    for entry in manifest["models"].values():
        assert entry["train_seconds"] >= 0
        assert entry["test_samples"] > 0
    # Augmented rows must never leak into the test split.
    assert manifest["split"]["train_rows"] >= manifest["split"]["train_samples"]
    assert manifest["split"]["test_samples"] < manifest["split"]["train_rows"]


def test_augmentation_only_adds_training_copies():
    glyphs = np.stack([to_glyph(shape_image(kind)) for kind in ("vbar", "hbar")])
    grown = augment_glyphs(glyphs, copies=2, seed=0)

    assert grown.shape == (6, 64, 64)
    assert grown.dtype == np.uint8
    # The originals stay first and unchanged; the rest are shifted/rotated copies.
    assert np.array_equal(grown[:2], glyphs)
    assert not np.array_equal(grown[2:4], glyphs)


def test_model_catalog_covers_every_saved_variant():
    expected = {
        "svm_hog.joblib", "knn_hog.joblib", "random_forest_hog.joblib",
        "svm_hog_pca.joblib", "knn_hog_pca.joblib", "random_forest_hog_pca.joblib",
    }
    assert {filename for filename, _label in MODEL_CATALOG.values()} == expected
    for engine, (filename, _label) in MODEL_CATALOG.items():
        assert engine_name_for(filename) == engine


def test_each_classifier_recognises_independently(tmp_path):
    """SVM, KNN and Random Forest must each read a page on their own."""
    dataset = load_dataset(make_dataset(tmp_path / "data", per_class=6))
    models_dir = tmp_path / "models"
    train_models(dataset, models_dir=models_dir, use_pca=False, svm_probabilities=False)

    status = discover_models(models_dir)
    for engine_name in ("ml-svm", "ml-knn", "ml-rf"):
        assert engine_name in status.available
        engine = MLRecognitionEngine(engine_name, status.available[engine_name])
        result = engine.recognize(page_with_shapes())

        assert result.engine == engine_name
        assert result.lines, f"{engine_name} must read the page on its own"
        assert " ".join(line.text for line in result.lines).strip()


def test_ml_engine_loads_saved_model_and_forms_text(tmp_path):
    dataset = load_dataset(make_dataset(tmp_path / "data", per_class=6))
    models_dir = tmp_path / "models"
    train_models(dataset, models_dir=models_dir, use_pca=False, svm_probabilities=False)

    status = discover_models(models_dir)
    assert status.trained
    assert "ml-knn" in status.available

    engine = MLRecognitionEngine("ml-knn", status.available["ml-knn"])
    result = engine.recognize(page_with_shapes())

    assert engine.confidence_available
    assert result.lines, "segmented cells should produce at least one text line"
    text = " ".join(line.text for line in result.lines)
    assert text.strip()
    for line in result.lines:
        assert 0.0 <= line.confidence <= 100.0
        assert line.box[2] > 0 and line.box[3] > 0


def test_discover_models_reports_untrained_directory(tmp_path):
    status = discover_models(tmp_path / "missing")
    assert not status.trained
    assert "train_ml_models.py" in status.to_dict()["hint"]


# -- API ---------------------------------------------------------------- #

def test_compare_endpoint_contract(monkeypatch):
    import io

    from PIL import Image

    from app import app

    payload = io.BytesIO()
    Image.new("RGB", (80, 40), "white").save(payload, "PNG")
    payload.seek(0)

    reading = {
        "width": 80, "height": 40,
        "engines": [{"engine": "ml-svm", "label": "SVM · HOG", "family": "ml",
                     "text": "ಕ", "passages": 1, "confidence": 90.0,
                     "ocr_ms": 3, "error": None}],
    }
    monkeypatch.setattr("app.service.compare", lambda data, engines=None: reading)
    response = app.test_client().post(
        "/api/compare", data={"image": (payload, "page.png")}
    )

    assert response.status_code == 200
    assert response.json["engines"][0]["engine"] == "ml-svm"
