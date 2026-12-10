"""Image preparation that preserves fine Kannada vowel signs and conjuncts."""
import cv2
import numpy as np


def prepare_image(
    image: np.ndarray,
    max_side: int,
    enhance_contrast: bool = False,
    deskew: bool = False,
    upscale_tiny: bool = True,
) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # CLAHE is optional because it can amplify camera noise in flat backgrounds.
    if enhance_contrast:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)
        l_channel = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_channel)
        image = cv2.cvtColor(cv2.merge((l_channel, a, b)), cv2.COLOR_LAB2BGR)

    if deskew:
        image = _deskew(image)

    # Never hard-threshold: binarization commonly removes Kannada diacritics.
    if upscale_tiny and min(image.shape[:2]) < 500:
        image = cv2.resize(image, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        scale *= 1.5
    return image, scale


def _deskew(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 180)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 120)
    if lines is None:
        return image
    angles = [theta * 180 / np.pi - 90 for _, theta in lines[:, 0]]
    angle = float(np.median([a for a in angles if abs(a) <= 15] or [0]))
    if abs(angle) < 0.2:
        return image
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
