"""HOG features for Kannada handwriting, implemented with NumPy and OpenCV.

The project deliberately avoids scikit-image: HOG is the core feature extractor
of the traditional-ML pipeline, so it lives here in readable code instead of
being imported from a second imaging library. `hog_features` computes oriented
gradient histograms per cell, normalises them per overlapping block (L2-Hys) and
returns one flat vector per glyph, ready for SVM / KNN / Random Forest.
"""
from __future__ import annotations

import cv2
import numpy as np

CHAR_SIZE = 64
CELL_SIZE = 8
BLOCK_CELLS = 2
ORIENTATION_BINS = 9


def to_glyph(image: np.ndarray, size: int = CHAR_SIZE, margin: float = 0.08) -> np.ndarray:
    """Normalise any glyph image to a `size` x `size` float-free ink mask.

    The output is uint8 with ink = 255 on a black background, aspect ratio
    preserved and the glyph centred. Training crops and page segments therefore
    look the same to the classifier, which matters more than pixel fidelity.
    """
    gray = _grayscale(image)
    ink = _isolate_ink(gray)
    points = cv2.findNonZero(ink)
    if points is None:
        return np.zeros((size, size), dtype=np.uint8)

    x, y, w, h = cv2.boundingRect(points)
    crop = ink[y:y + h, x:x + w]

    inner = max(1, int(round(size * (1.0 - 2.0 * margin))))
    scale = min(inner / w, inner / h)
    resized = cv2.resize(
        crop, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.zeros((size, size), dtype=np.uint8)
    top = (size - resized.shape[0]) // 2
    left = (size - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas


def hog_features(
    glyph: np.ndarray,
    cell_size: int = CELL_SIZE,
    block_cells: int = BLOCK_CELLS,
    bins: int = ORIENTATION_BINS,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Return the HOG descriptor of one square glyph.

    Gradients come from a 3x3 Sobel operator; each pixel votes into the two
    neighbouring orientation bins with linear weights. Blocks of 2x2 cells with
    stride 1 are L2-Hys normalised (clip at 0.2, renormalise) so lighting and
    stroke thickness matter less than stroke direction and shape.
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

    float_image = image.astype(np.float32)
    gx = cv2.Sobel(float_image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(float_image, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    angle = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0

    cells_y = height // cell
    cells_x = width // cell
    bin_width = 180.0 / bins
    position = angle / bin_width
    low = np.floor(position).astype(np.int32) % bins
    high = (low + 1) % bins
    weight = position - np.floor(position)

    rows = np.arange(height) // cell
    cols = np.arange(width) // cell
    cell_index = rows[:, None] * cells_x + cols[None, :]

    histograms = np.zeros((cells_y * cells_x, bins), dtype=np.float32)
    flat_index = cell_index.ravel()
    low_flat = low.ravel()
    high_flat = high.ravel()
    magnitude_flat = magnitude.ravel()
    weight_flat = weight.ravel()

    np.add.at(histograms, (flat_index, low_flat), magnitude_flat * (1.0 - weight_flat))
    np.add.at(histograms, (flat_index, high_flat), magnitude_flat * weight_flat)
    histograms = histograms.reshape(cells_y, cells_x, bins)

    if cells_y < block_cells or cells_x < block_cells:
        raise ValueError("Glyph is too small for a HOG block.")

    blocks_y = cells_y - block_cells + 1
    blocks_x = cells_x - block_cells + 1
    blocks = np.empty((blocks_y, blocks_x, block_cells, block_cells, bins), dtype=np.float32)
    for dy in range(block_cells):
        for dx in range(block_cells):
            blocks[:, :, dy, dx, :] = histograms[
                dy:dy + blocks_y, dx:dx + blocks_x, :
            ]

    blocks = blocks.reshape(blocks_y * blocks_x, block_cells * block_cells * bins)
    norms = np.linalg.norm(blocks, axis=1, keepdims=True)
    blocks = blocks / np.maximum(norms, epsilon)
    blocks = np.clip(blocks, 0.0, 0.2)
    norms = np.linalg.norm(blocks, axis=1, keepdims=True)
    blocks = blocks / np.maximum(norms, epsilon)
    return blocks.astype(np.float32).ravel()


def feature_matrix(glyphs: np.ndarray, cell_size: int = CELL_SIZE) -> np.ndarray:
    """HOG descriptors for a batch of glyphs shaped (N, H, W)."""
    glyphs = np.asarray(glyphs)
    if glyphs.ndim == 2:
        glyphs = glyphs[None, ...]
    if glyphs.ndim != 3:
        raise ValueError("Expected a stack of 2-D glyphs.")
    return np.vstack([hog_features(glyph, cell_size=cell_size) for glyph in glyphs])


def augment_glyph(
    glyph: np.ndarray,
    rng: np.random.Generator,
    max_shift: float = 2.0,
    max_angle: float = 6.0,
    scale_range: tuple[float, float] = (0.9, 1.1),
) -> np.ndarray:
    """Return one small random variation of a normalised glyph.

    Handwriting datasets are small and every writer draws a little differently,
    so the trainer adds shifted, rotated and rescaled copies of the *training*
    glyphs. The test split is never augmented.
    """
    height, width = glyph.shape[:2]
    angle = float(rng.uniform(-max_angle, max_angle))
    scale = float(rng.uniform(*scale_range))
    matrix = cv2.getRotationMatrix2D((width / 2.0 - 0.5, height / 2.0 - 0.5), angle, scale)
    matrix[0, 2] += float(rng.uniform(-max_shift, max_shift))
    matrix[1, 2] += float(rng.uniform(-max_shift, max_shift))
    return cv2.warpAffine(
        glyph, matrix, (width, height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )


def augment_glyphs(
    glyphs: np.ndarray, copies: int = 2, seed: int = 0
) -> np.ndarray:
    """Stack `copies` random variants after the original glyphs.

    Returns the original stack first, then `copies` augmented stacks, so a caller
    that already indexed the originals can keep them.
    """
    glyphs = np.asarray(glyphs)
    if copies <= 0 or not len(glyphs):
        return glyphs
    rng = np.random.default_rng(seed)
    stacks = [glyphs]
    for _ in range(int(copies)):
        stacks.append(np.stack([augment_glyph(glyph, rng) for glyph in glyphs]))
    return np.concatenate(stacks, axis=0)


def _grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.shape[2] == 3 else image[:, :, 0]
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _isolate_ink(gray: np.ndarray) -> np.ndarray:
    """Return a binary glyph with ink = 255, choosing polarity automatically."""
    if float(gray.min()) == float(gray.max()):
        return np.zeros_like(gray)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    if float(np.mean(border)) > 127.0:  # background is white, so ink is dark
        binary = cv2.bitwise_not(binary)
    return binary
