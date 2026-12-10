"""Dataset loading for traditional ML training (images -> HOG -> classifiers).

Two on-disk layouts are supported. Both are validated before training so a
missing or misnamed dataset fails with instructions instead of an empty model.

Layout A - one folder per character (the usual Kaggle layout)::

    data/kannada-chars/
        ಅ/0001.png
        ಅ/0002.png
        ಕ/0001.png
        ...

Layout B - a CSV index, needed when writer metadata exists::

    data/kannada-chars/
        images/0001.png
        labels.csv

    labels.csv:
        image,label,writer
        images/0001.png,ಅ,w01

`label` may be the Kannada character itself or a class name such as `ka`; put a
`labels.json` in the models directory to map class names to Kannada characters
for text formation. `writer` is optional but strongly recommended: when present,
the training script splits by writer so the same handwriting never appears in
both train and test.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .feature_extraction import CHAR_SIZE, to_glyph

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
CSV_COLUMNS = ("image", "label")


class DatasetError(RuntimeError):
    """Raised when a dataset cannot be found or does not match the contract."""


@dataclass
class Dataset:
    X: np.ndarray                 # (N, size, size) uint8 glyphs
    y: np.ndarray                 # (N,) string labels
    writers: np.ndarray           # (N,) writer ids, empty string when unknown
    root: Path
    per_class: dict[str, int]
    skipped: int

    @property
    def has_writers(self) -> bool:
        return bool(self.writers.size) and any(writer for writer in self.writers)

    @property
    def labels(self) -> list[str]:
        return sorted(self.per_class)

    def summary(self) -> dict:
        return {
            "root": str(self.root),
            "samples": int(self.X.shape[0]),
            "classes": len(self.per_class),
            "per_class": self.per_class,
            "skipped": self.skipped,
            "writers": len({writer for writer in self.writers if writer}),
            "image_side": int(self.X.shape[1]),
        }


def load_dataset(
    root: str | Path,
    labels_csv: str | Path | None = None,
    size: int = CHAR_SIZE,
    limit_per_class: int | None = None,
) -> Dataset:
    """Read a labelled Kannada handwriting dataset into normalised glyphs."""
    root = Path(root).expanduser().resolve()
    if not root.exists():
        raise DatasetError(
            f"Dataset folder not found: {root}\n"
            "See DATASET.md for the two supported layouts, or run\n"
            "  python scripts/train_ml_models.py --dataset <folder>"
        )

    index = Path(labels_csv) if labels_csv else root / "labels.csv"
    if index.exists():
        samples = _samples_from_csv(root, index)
    elif labels_csv:
        raise DatasetError(f"CSV index not found: {index}")
    else:
        samples = _samples_from_folders(root)

    if not samples:
        raise DatasetError(
            f"No labelled images found under {root}.\n"
            "Expected either <root>/<label>/<image> or <root>/labels.csv."
        )

    if limit_per_class:
        samples = _limit(samples, limit_per_class)

    glyphs = []
    labels = []
    writers = []
    skipped = 0
    for path, label, writer in samples:
        image = read_image(path)
        if image is None:
            skipped += 1
            continue
        glyphs.append(to_glyph(image, size=size))
        labels.append(label)
        writers.append(writer)

    if not glyphs:
        raise DatasetError(f"Every image under {root} failed to decode.")

    per_class: dict[str, int] = {}
    for label in labels:
        per_class[label] = per_class.get(label, 0) + 1

    return Dataset(
        X=np.stack(glyphs),
        y=np.asarray(labels, dtype=object),
        writers=np.asarray(writers, dtype=object),
        root=root,
        per_class=dict(sorted(per_class.items())),
        skipped=skipped,
    )


def read_image(path: str | Path) -> np.ndarray | None:
    """Read a grayscale image without OpenCV's non-ASCII path limitation.

    `cv2.imread` takes a narrow byte path on Windows, so a dataset whose class
    folders are named with Kannada characters would silently return None.
    Reading the bytes in Python and decoding in memory avoids that entirely.
    """
    try:
        buffer = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)


def _samples_from_csv(root: Path, index: Path) -> list[tuple[Path, str, str]]:
    samples = []
    with index.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = {name.strip().lower() for name in (reader.fieldnames or [])}
        missing = [column for column in CSV_COLUMNS if column not in columns]
        if missing:
            raise DatasetError(
                f"{index} is missing column(s): {', '.join(missing)}.\n"
                "Header must be: image,label,writer (writer optional)."
            )
        for row in reader:
            row = {str(key).strip().lower(): (value or "").strip() for key, value in row.items()}
            relative = row.get("image", "")
            label = row.get("label", "")
            if not relative or not label:
                continue
            path = (root / relative).resolve()
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if not path.exists():
                continue
            samples.append((path, label, row.get("writer", "")))
    return samples


def _samples_from_folders(root: Path) -> list[tuple[Path, str, str]]:
    samples = []
    for class_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for image_path in sorted(class_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
                samples.append((image_path, class_dir.name, ""))
    return samples


def _limit(samples: list[tuple[Path, str, str]], limit: int) -> list[tuple[Path, str, str]]:
    counts: dict[str, int] = {}
    kept = []
    for sample in samples:
        label = sample[1]
        if counts.get(label, 0) >= limit:
            continue
        counts[label] = counts.get(label, 0) + 1
        kept.append(sample)
    return kept
