import io
import os
import shutil

# The Flask app builds its service on import; tests install engines themselves.
os.environ.setdefault("KANNADA_LENS_SKIP_WARMUP", "1")
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from config import TESSDATA_DIR
from kannada_lens.ocr import TesseractEngine


def test_process_endpoint():
    from app import app
    image = Image.new("RGB", (100, 60), "white")
    payload = io.BytesIO(); image.save(payload, "PNG"); payload.seek(0)
    result = {
        "lines": [], "width": 100, "height": 60, "engine": "tesseract",
        "engine_label": "Tesseract 5", "has_confidence": True,
        "ocr_ms": 1, "translation_ms": 0,
    }
    with patch("app.service.process", return_value=result):
        response = app.test_client().post(
            "/api/process", data={"image": (payload, "test.png"), "engine": "tesseract"}
        )
    assert response.status_code == 200
    assert response.json["width"] == 100


def test_process_endpoint_with_real_clear_fixture():
    """Real OCR through the endpoint, with the model warm-up thread bypassed."""
    if not (os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
            or Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").exists()):
        pytest.skip("Tesseract executable is not installed")

    from app import app, service

    # The handwriting model loads in a background thread; this test is about the
    # HTTP contract and Tesseract, so the engine is installed directly instead.
    service.engines.setdefault("tesseract", TesseractEngine(TESSDATA_DIR, 35))
    service.state = "ready"

    fixture = Path(__file__).parent / "fixtures" / "clear-word.png"
    with patch.object(
        service.translator, "translate", side_effect=lambda texts: ([""] * len(texts), 0)
    ):
        with fixture.open("rb") as image:
            response = app.test_client().post(
                "/api/process",
                data={"image": (image, "clear-word.png"), "engine": "tesseract"},
            )
    assert response.status_code == 200
    assert [line["text"] for line in response.json["lines"]] == ["ಕನ್ನಡ"]
