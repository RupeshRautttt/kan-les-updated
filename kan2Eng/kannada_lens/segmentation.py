"""Kannada-aware page segmentation: lines, glyph cells and word gaps.

Kannada is not a connected-component-per-character script. A base consonant can
carry a vowel sign above or below it (ಕಿ, ಕು), a virama with a subscript
consonant (ಕ್ಕ), and a length mark that overlaps the base. Splitting every
connected component into its own "character" therefore destroys valid glyphs.

`segment_page` groups components in two passes:

1. Components whose vertical extents overlap become one text line.
2. Inside a line, components whose horizontal extents overlap are merged into
   one glyph cell, so a vowel sign sitting over/under its base survives as one
   symbol. Components that only touch side-by-side stay separate, because those
   are usually distinct characters.

This is a heuristic, not a Unicode rewriter. Cells are what the classifier is
trained on, so the training dataset must be cropped the same way (see
`DATASET.md`). Cells that a script rule would join but geometry separates are
reported in the docs as a known limitation, not silently "fixed" by guessing.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MIN_COMPONENT_AREA_RATIO = 0.00002   # keep small marks, drop sensor noise
LINE_VERTICAL_OVERLAP = 0.5          # share of the shorter component in a line
MARK_HORIZONTAL_OVERLAP = 0.22       # vowel signs sit over their base
BROKEN_STROKE_GAP_RATIO = 0.10       # of line height, join a snapped stroke
WORD_GAP_RATIO = 1.05                # of median cell height, separates words


@dataclass(frozen=True)
class GlyphCell:
    """One segmented symbol, in the coordinate space of the input image."""

    box: tuple[int, int, int, int]
    line: int
    word: int


@dataclass
class Segmentation:
    cells: list[GlyphCell]
    mask: np.ndarray
    line_count: int


def binarize(image: np.ndarray, denoise: bool = True) -> np.ndarray:
    """Return an ink mask (ink = 255) with uneven lighting removed.

    The pipeline is grayscale -> noise removal -> background flattening ->
    adaptive threshold. Adaptive thresholding keeps faint pencil strokes that a
    single global cutoff loses, and the background division stops a shadow from
    turning half the page into "ink".
    """
    gray = _grayscale(image)

    if denoise:
        # Median blur removes salt-and-pepper noise cheaply; the bilateral pass
        # then smooths paper texture while keeping stroke edges.
        gray = cv2.medianBlur(gray, 3)
        gray = cv2.bilateralFilter(gray, 5, 45, 45)

    # Estimate illumination with a wide blur and divide it out, then stretch.
    sigma = max(15.0, min(gray.shape[:2]) / 18.0)
    background = cv2.GaussianBlur(gray, (0, 0), sigma)
    flat = cv2.divide(gray, background, scale=255)
    flat = cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX)

    block = _odd(max(15, min(51, int(min(flat.shape[:2]) / 14))))
    mask = cv2.adaptiveThreshold(
        flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 10
    )
    # Close 1-pixel breaks in thin diagonal strokes without bridging characters.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    return mask


def segment_page(image: np.ndarray, denoise: bool = True) -> Segmentation:
    """Segment an image into text lines, glyph cells and word groups."""
    mask = binarize(image, denoise=denoise)
    components = _components(mask)
    if not components:
        return Segmentation([], mask, 0)

    lines = _group_lines(components)
    cells: list[GlyphCell] = []
    for line_index, line_components in enumerate(lines):
        cell_boxes = _group_cells(line_components)
        heights = [box[3] for box in cell_boxes]
        typical_height = float(np.median(heights)) if heights else 1.0
        word = 0
        previous_right = None
        for box in cell_boxes:
            if previous_right is not None:
                gap = box[0] - previous_right
                if gap > WORD_GAP_RATIO * typical_height:
                    word += 1
            cells.append(GlyphCell(box, line_index, word))
            previous_right = box[0] + box[2]

    return Segmentation(cells, mask, len(lines))


def crop_cells(image: np.ndarray, segmentation: Segmentation, pad: int = 2) -> list[np.ndarray]:
    """Crop each glyph cell from the original image, with a small margin."""
    gray = _grayscale(image)
    height, width = gray.shape[:2]
    crops = []
    for cell in segmentation.cells:
        x, y, w, h = cell.box
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(width, x + w + pad), min(height, y + h + pad)
        crops.append(gray[y0:y1, x0:x1])
    return crops


def _group_lines(components: list[tuple[int, int, int, int]]) -> list[list[tuple[int, int, int, int]]]:
    lines: list[dict] = []
    for box in sorted(components, key=lambda item: (item[1], item[0])):
        x, y, w, h = box
        placed = False
        for line in lines:
            lx, ly, lw, lh = line["box"]
            overlap = max(0, min(y + h, ly + lh) - max(y, ly))
            if overlap >= LINE_VERTICAL_OVERLAP * min(h, lh):
                line["boxes"].append(box)
                line["box"] = _union(line["box"], box)
                placed = True
                break
        if not placed:
            lines.append({"boxes": [box], "box": box})
    lines.sort(key=lambda line: line["box"][1])
    return [line["boxes"] for line in lines]


def _group_cells(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    cells: list[tuple[int, int, int, int]] = []
    for box in sorted(boxes, key=lambda item: item[0]):
        if not cells:
            cells.append(box)
            continue
        current = cells[-1]
        cx, cy, cw, ch = current
        x, y, w, h = box
        horizontal = min(x + w, cx + cw) - max(x, cx)
        contained = x >= cx - 0.1 * cw and x + w <= cx + cw + 0.1 * cw
        touching = x - (cx + cw) <= BROKEN_STROKE_GAP_RATIO * max(h, ch)

        # Merge marks that sit above/below (horizontal overlap) and strokes that
        # snap apart; keep genuinely separate neighbouring characters apart.
        if (horizontal > MARK_HORIZONTAL_OVERLAP * min(cw, w)) or contained or touching:
            cells[-1] = _union(current, box)
        else:
            cells.append(box)
    return cells


def _components(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    minimum = max(6, int(MIN_COMPONENT_AREA_RATIO * mask.shape[0] * mask.shape[1]))
    boxes = []
    for index in range(1, count):  # 0 is the background
        x, y, w, h, area = stats[index]
        if area < minimum:
            continue
        boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def _union(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    left = min(a[0], b[0])
    top = min(a[1], b[1])
    right = max(a[0] + a[2], b[0] + b[2])
    bottom = max(a[1] + a[3], b[1] + b[3])
    return left, top, right - left, bottom - top


def _grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.shape[2] == 3 else image[:, :, 0]
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _odd(value: int) -> int:
    return value if value % 2 else value + 1
