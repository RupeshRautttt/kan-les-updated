"""

What it does, in order:

    1. read labelled character images      folder per class
    2. isolate the ink and centre the glyph  to_glyph()
    3. describe the glyph with HOG           hog_features() -> 1764 numbers
    4. split train / test 80/20              train_test_split()
    5. train an RBF SVM                      SVC(C=10, gamma="scale")
    6. report accuracy, precision, recall, F1 on the held-out 20%
    7. save the model with joblib            svm_hog.joblib
    8. later: load it and read one image     predict_character()



Usage:

    python svm_model.py train --dataset data/kannada-chars
    python svm_model.py predict --image sample.png

Needs: opencv-python, numpy, scikit-learn, joblib (already in this project).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# ---------------------------------------------------------------- settings
CHAR_SIZE = 64          # every glyph becomes 64 x 64 pixels
CELL_SIZE = 8           # HOG cell: 8 x 8 pixels
BLOCK_CELLS = 2         # HOG block: 2 x 2 cells (50% overlap)
ORIENTATION_BINS = 9    # gradient directions per cell
TEST_SIZE = 0.2
RANDOM_STATE = 0
SVM_PARAMS = dict(
    kernel="rbf",
    C=10.0,
    gamma="scale",
    class_weight="balanced",
    probability=True,
    random_state=RANDOM_STATE,
)
DEFAULT_MODEL = "svm_hog.joblib"


# ------------------------------------------------------------- image steps
def _grayscale(image: np.ndarray) -> np.ndarray:
    """Return one 8-bit grey image from whatever OpenCV loaded."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.shape[2] == 3 else image[:, :, 0]
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def isolate_ink(gray: np.ndarray) -> np.ndarray:
    """Return a binary image with the ink white (255) and the paper black (0).

    Otsu picks the threshold; the border tells us which side is paper, so both
    dark-on-white scans and white-on-dark photos come out the same way.
    """
    if float(gray.min()) == float(gray.max()):
        return np.zeros_like(gray)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    if float(np.mean(border)) > 127.0:
        binary = cv2.bitwise_not(binary)
    return binary


def to_glyph(image: np.ndarray, size: int = CHAR_SIZE, margin: float = 0.08) -> np.ndarray:
    """Crop the character, keep its shape, centre it on a size x size canvas.

    Training images and test images must look the same to the SVM, so every
    glyph goes through this function.
    """
    ink = isolate_ink(_grayscale(image))
    points = cv2.findNonZero(ink)
    if points is None:
        return np.zeros((size, size), dtype=np.uint8)

    x, y, w, h = cv2.boundingRect(points)
    crop = ink[y:y + h, x:x + w]

    inner = max(1, int(round(size * (1.0 - 2.0 * margin))))
    scale = min(inner / w, inner / h)
    resized = cv2.resize(
        crop,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.zeros((size, size), dtype=np.uint8)
    top = (size - resized.shape[0]) // 2
    left = (size - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas


# --------------------------------------------------------------- HOG steps
def hog_features(
    glyph: np.ndarray,
    cell_size: int = CELL_SIZE,
    block_cells: int = BLOCK_CELLS,
    bins: int = ORIENTATION_BINS,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Return the HOG descriptor of one square glyph as a flat float32 vector.

    1764 values for a 64 x 64 glyph: 7 x 7 blocks, each block 2 x 2 cells,
    each cell 9 direction bins.
    """
    image = glyph if glyph.ndim == 2 else _grayscale(glyph)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    cell = max(2, int(cell_size))
    height = (image.shape[0] // cell) * cell
    width = (image.shape[1] // cell) * cell
    if height == 0 or width == 0:
        raise ValueError("Glyph is smaller than one HOG cell.")
    image = image[:height, :width]

    # 1. gradient of the ink, from a 3 x 3 Sobel operator
    float_image = image.astype(np.float32)
    gx = cv2.Sobel(float_image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(float_image, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    angle = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0

    cells_y = height // cell
    cells_x = width // cell

    # 2. every pixel votes into the two nearest direction bins
    bin_width = 180.0 / bins
    position = angle / bin_width
    low = np.floor(position).astype(np.int32) % bins
    high = (low + 1) % bins
    weight = position - np.floor(position)

    rows = np.arange(height) // cell
    cols = np.arange(width) // cell
    cell_index = rows[:, None] * cells_x + cols[None, :]

    histograms = np.zeros((cells_y * cells_x, bins), dtype=np.float32)
    np.add.at(histograms, (cell_index.ravel(), low.ravel()),
              magnitude.ravel() * (1.0 - weight.ravel()))
    np.add.at(histograms, (cell_index.ravel(), high.ravel()),
              magnitude.ravel() * weight.ravel())
    histograms = histograms.reshape(cells_y, cells_x, bins)

    if cells_y < block_cells or cells_x < block_cells:
        raise ValueError("Glyph is too small for a HOG block.")

    # 3. group cells into overlapping blocks
    blocks_y = cells_y - block_cells + 1
    blocks_x = cells_x - block_cells + 1
    blocks = np.empty((blocks_y, blocks_x, block_cells, block_cells, bins), dtype=np.float32)
    for dy in range(block_cells):
        for dx in range(block_cells):
            blocks[:, :, dy, dx, :] = histograms[dy:dy + blocks_y, dx:dx + blocks_x, :]

    # 4. L2-Hys normalise each block, so light and stroke width matter less
    blocks = blocks.reshape(blocks_y * blocks_x, block_cells * block_cells * bins)
    norms = np.linalg.norm(blocks, axis=1, keepdims=True)
    blocks = blocks / np.maximum(norms, epsilon)
    blocks = np.clip(blocks, 0.0, 0.2)
    norms = np.linalg.norm(blocks, axis=1, keepdims=True)
    blocks = blocks / np.maximum(norms, epsilon)
    return blocks.astype(np.float32).ravel()


def feature_matrix(glyphs: np.ndarray, cell_size: int = CELL_SIZE) -> np.ndarray:
    """HOG descriptors for a stack of glyphs shaped (N, H, W)."""
    glyphs = np.asarray(glyphs)
    if glyphs.ndim == 2:
        glyphs = glyphs[None, ...]
    if glyphs.ndim != 3:
        raise ValueError("Expected a stack of 2-D glyphs.")
    return np.vstack([hog_features(glyph, cell_size=cell_size) for glyph in glyphs])


def augment_glyph(glyph: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One small random copy of a glyph: shifted, turned and scaled a little."""
    height, width = glyph.shape[:2]
    angle = float(rng.uniform(-6.0, 6.0))
    scale = float(rng.uniform(0.9, 1.1))
    matrix = cv2.getRotationMatrix2D((width / 2.0 - 0.5, height / 2.0 - 0.5), angle, scale)
    matrix[0, 2] += float(rng.uniform(-2.0, 2.0))
    matrix[1, 2] += float(rng.uniform(-2.0, 2.0))
    return cv2.warpAffine(
        glyph, matrix, (width, height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )


# ------------------------------------------------------------- dataset step
def load_folder_dataset(root: str | Path, limit_per_class: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Read `root/<character>/<image>` into a glyph stack and a label array."""
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    glyphs: list[np.ndarray] = []
    labels: list[str] = []
    for class_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        files = sorted(
            path for path in class_dir.iterdir()
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        )
        if limit_per_class:
            files = files[:limit_per_class]
        for path in files:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            glyphs.append(to_glyph(image))
            labels.append(class_dir.name)

    if not glyphs:
        raise ValueError(f"No character images found under {root}")
    return np.stack(glyphs), np.asarray(labels)


# -------------------------------------------------------------- train / use
def train_svm(
    dataset_root: str | Path,
    model_path: str | Path = DEFAULT_MODEL,
    limit_per_class: int | None = None,
    augment_copies: int = 2,
) -> dict:
    """Train the SVM and save it. Returns the measured metrics."""
    glyphs, labels = load_folder_dataset(dataset_root, limit_per_class=limit_per_class)
    features = feature_matrix(glyphs)

    classes = sorted(set(labels.tolist()))
    if len(classes) < 2:
        raise ValueError(f"The SVM needs at least two classes, found {classes}.")

    counts = np.unique(labels, return_counts=True)[1]
    train_index, test_index = train_test_split(
        np.arange(len(labels)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels if counts.min() >= 2 else None,
    )

    # 1. describe the training glyphs
    X_train = features[train_index]
    y_train = labels[train_index]

    # 2. add a few shifted / turned copies - training rows only, never test rows
    if augment_copies > 0:
        rng = np.random.default_rng(RANDOM_STATE)
        copies = [np.stack([augment_glyph(glyph, rng) for glyph in glyphs[train_index]])
                  for _ in range(augment_copies)]
        X_train = np.vstack([X_train, feature_matrix(np.concatenate(copies, axis=0))])
        y_train = np.concatenate([y_train, np.tile(y_train, augment_copies)])

    # 3. fit the SVM
    model = SVC(**SVM_PARAMS)
    model.fit(X_train, y_train)

    # 4. score on the rows the SVM never saw
    predictions = model.predict(features[test_index])
    y_test = labels[test_index]
    precision, recall, f1, _support = precision_recall_fscore_support(
        y_test, predictions, average="macro", zero_division=0
    )
    metrics = {
        "classes": len(classes),
        "samples": int(len(labels)),
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision_macro": round(float(precision), 4),
        "recall_macro": round(float(recall), 4),
        "f1_macro": round(float(f1), 4),
        "labels": classes,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=classes).tolist(),
        "per_class_report": classification_report(
            y_test, predictions, labels=classes, zero_division=0, output_dict=True
        ),
    }

    # 5. save the model bundle: everything needed to read a new image later
    joblib.dump(
        {
            "estimator": model,
            "image_side": CHAR_SIZE,
            "cell_size": CELL_SIZE,
            "labels": classes,
            "metrics": {key: value for key, value in metrics.items()
                        if key not in {"per_class_report", "confusion_matrix"}},
        },
        Path(model_path),
        compress=3,
    )
    return metrics


def load_svm(model_path: str | Path = DEFAULT_MODEL):
    """Load a saved SVM bundle."""
    return joblib.load(Path(model_path))


def predict_character(image: np.ndarray | str | Path, bundle=None, model_path: str | Path = DEFAULT_MODEL) -> dict:
    """Read one character image. Returns the label and the confidence in percent."""
    if bundle is None:
        bundle = load_svm(model_path)
    if not isinstance(image, np.ndarray):
        image = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {image}")

    glyph = to_glyph(image, bundle.get("image_side", CHAR_SIZE))
    row = hog_features(glyph, cell_size=bundle.get("cell_size", CELL_SIZE)).reshape(1, -1)

    model = bundle["estimator"]
    label = str(model.predict(row)[0])
    confidence = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(row)[0]
        index = list(model.classes_).index(label)
        confidence = round(float(probabilities[index]) * 100.0, 1)
    return {"character": label, "confidence": confidence}


# ---------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HOG + SVM Kannada character classifier.")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train and save the model")
    train.add_argument("--dataset", required=True, help="folder with one sub-folder per character")
    train.add_argument("--model", default=DEFAULT_MODEL, help="where to save the model")
    train.add_argument("--limit", type=int, default=None, help="max images per class")
    train.add_argument("--augment", type=int, default=2, help="extra training copies (0 = off)")

    predict = sub.add_parser("predict", help="read one character image")
    predict.add_argument("--image", required=True, help="image of one character")
    predict.add_argument("--model", default=DEFAULT_MODEL, help="saved model to use")

    args = parser.parse_args(argv)
    if args.command == "train":
        metrics = train_svm(args.dataset, args.model, args.limit, args.augment)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        print(f"\nModel saved to {args.model}")
        return 0

    print(json.dumps(predict_character(args.image, model_path=args.model), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
