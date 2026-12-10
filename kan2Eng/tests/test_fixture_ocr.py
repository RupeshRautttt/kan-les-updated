"""Regression tests for the user-supplied Kannada images."""
from pathlib import Path
import os
import shutil

import cv2
import pytest

from config import TESSDATA_DIR
from kannada_lens.ocr import TesseractEngine
from kannada_lens.preprocess import prepare_image

FIXTURES = Path(__file__).parent / "fixtures"


def normalize(text: str) -> str:
    return " ".join(text.split())


@pytest.fixture(scope="module")
def engine():
    command = os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
    if not command:
        default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        command = str(default) if default.exists() else None
    if not command:
        pytest.skip("Tesseract executable is not installed")
    os.environ["TESSERACT_CMD"] = command
    return TesseractEngine(TESSDATA_DIR, min_confidence=35)


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("clear-word.png", "ಕನ್ನಡ"),
        (
            "printed-poem.jpg",
            "ಜೀವನ ಎಂದರೆ ನಿಮ್ಮನ್ನು ನೀವು ನೋಡಿಕೊಳ್ಳುವುದಲ್ಲ, "
            "ನಿಮ್ಮನ್ನು ನೀವು ರೂಪಿಸಿಕೊಳ್ಳುವುದು. ನಂದಿ",
        ),
    ],
)
def test_printed_fixture_exactly(engine, filename, expected):
    image = cv2.imread(str(FIXTURES / filename))
    prepared, _ = prepare_image(image, max_side=2400)
    result = engine.recognize(prepared)
    actual = normalize(" ".join(line.text for line in result.lines))
    assert actual == normalize(expected)


def test_handwriting_is_flagged_low_confidence(engine):
    image = cv2.imread(str(FIXTURES / "handwriting.jpg"))
    prepared, _ = prepare_image(image, max_side=2400)
    result = engine.recognize(prepared)
    assert result.lines
    assert sum(line.confidence for line in result.lines) / len(result.lines) < 70
