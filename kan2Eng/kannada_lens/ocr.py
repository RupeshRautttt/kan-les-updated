"""Common OCR adapters. IndicOCR is the handwriting engine; Tesseract is the fallback."""
from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
import os
import time
import cv2
import numpy as np
from .huggingface import auth_kwargs
from .types import OCRResult, TextLine

KANNADA = range(0x0C80, 0x0D00)

WINDOWS_TESSERACT_CANDIDATES = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)


def contains_kannada(text: str) -> bool:
    return any(ord(char) in KANNADA for char in text)


class OCREngine(ABC):
    name: str
    label: str = ""
    confidence_available: bool = True

    @abstractmethod
    def recognize(self, image: np.ndarray) -> OCRResult:
        raise NotImplementedError


class TesseractEngine(OCREngine):
    name = "tesseract"
    label = "Tesseract 5 · printed text"

    def __init__(self, tessdata_dir: Path, min_confidence: float = 35):
        import pytesseract
        self.pytesseract = pytesseract
        command = os.getenv("TESSERACT_CMD")
        if command:
            pytesseract.pytesseract.tesseract_cmd = command
        else:
            for candidate in WINDOWS_TESSERACT_CANDIDATES:
                if Path(candidate).exists():
                    pytesseract.pytesseract.tesseract_cmd = candidate
                    break
        # TESSDATA_PREFIX is used instead of --tessdata-dir: pytesseract passes
        # config strings through shlex, which leaves quotes inside the argument
        # and breaks paths containing spaces.
        os.environ["TESSDATA_PREFIX"] = str(tessdata_dir)
        self.config = "--oem 1 --psm 11"
        self.min_confidence = min_confidence
        # Fail early with a useful message instead of failing on the first upload.
        if not (tessdata_dir / "kan.traineddata").exists():
            raise RuntimeError("Missing tessdata/kan.traineddata. Run scripts/download_tessdata.py.")
        pytesseract.get_tesseract_version()

    def recognize(self, image: np.ndarray) -> OCRResult:
        start = time.perf_counter()
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        data = self.pytesseract.image_to_data(
            rgb, lang="kan+eng", config=self.config,
            output_type=self.pytesseract.Output.DICT,
        )
        words = []
        for i, raw in enumerate(data["text"]):
            text = raw.strip()
            try:
                confidence = float(data["conf"][i])
            except (TypeError, ValueError):
                continue
            if text and confidence >= 0:
                words.append({
                    "text": text, "confidence": confidence,
                    "box": (data["left"][i], data["top"][i], data["width"][i], data["height"][i]),
                })
        lines = merge_words(words, self.min_confidence)
        h, w = image.shape[:2]
        return OCRResult(lines, w, h, self.name, round((time.perf_counter() - start) * 1000))


class EasyOCREngine(OCREngine):
    name = "easyocr"
    label = "EasyOCR · scene text"

    def __init__(self, min_confidence: float = 35):
        import easyocr
        self.reader = easyocr.Reader(["kn", "en"], gpu=_cuda_available())
        self.min_confidence = min_confidence

    def recognize(self, image: np.ndarray) -> OCRResult:
        start = time.perf_counter()
        lines = []
        for points, text, confidence in self.reader.readtext(image):
            xs, ys = zip(*points)
            box = (round(min(xs)), round(min(ys)), round(max(xs) - min(xs)), round(max(ys) - min(ys)))
            if contains_kannada(text) and confidence * 100 >= self.min_confidence and len(text.strip()) > 1:
                lines.append(TextLine(text.strip(), box, round(confidence * 100, 1)))
        lines.sort(key=lambda line: (line.box[1], line.box[0]))
        h, w = image.shape[:2]
        return OCRResult(lines, w, h, self.name, round((time.perf_counter() - start) * 1000))


class IndicOCREngine(OCREngine):
    """Bodhan/AI4Bharat IndicOCR: layout detection plus a 0.8B page recognizer.

    Reads printed and handwritten Kannada (and 21 more Indic languages). The
    model has no per-block confidence score, so results are reported without one
    rather than with a made-up number.
    """

    name = "indicocr"
    label = "IndicOCR · handwriting + print"
    confidence_available = False

    def __init__(self, model_dir: Path, device: str = "cpu", max_tokens: int = 1024):
        import sys
        import torch

        torch.set_num_threads(max(1, os.cpu_count() or 4))
        _allow_models_without_hub_kernels()
        if str(model_dir) not in sys.path:
            sys.path.insert(0, str(model_dir))
        from indic_ocr import IndicOCR  # ships inside the model repository

        self.IndicOCR = IndicOCR
        self.model_dir = Path(model_dir)
        self.device = device
        self.max_tokens = max_tokens
        self.parser = IndicOCR.from_pretrained(
            self.model_dir,
            device=device,
            max_new_tokens=max_tokens,
            dedup_mode="text_only",
        )

    def recognize(self, image: np.ndarray) -> OCRResult:
        import tempfile
        from PIL import Image

        start = time.perf_counter()
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        page = Image.fromarray(rgb)
        # IndicOCR accepts an image path. The temporary page lives in the OS temp
        # folder and is removed before this method returns.
        with tempfile.TemporaryDirectory(prefix="kannada-lens-") as folder:
            page_path = os.path.join(folder, "page.png")
            page.save(page_path, format="PNG")
            record = self.parser.parse(page_path)

        h, w = image.shape[:2]
        lines = []
        for block in record.get("blocks", []):
            text = _clean_block_text(block.get("text") or "")
            box = block.get("bbox_xyxy") or (0, 0, w, h)
            if not text:
                continue
            x0, y0, x1, y1 = (float(value) for value in box)
            lines.append(TextLine(
                text=text,
                box=(round(x0), round(y0), round(max(1.0, x1 - x0)), round(max(1.0, y1 - y0))),
                confidence=0.0,
                label=str(block.get("label") or ""),
            ))

        # A page that is entirely English still deserves a result, so a Kannada
        # filter is only applied when the page also contains Kannada.
        if any(contains_kannada(line.text) for line in lines):
            lines = [line for line in lines if contains_kannada(line.text)]
        lines.sort(key=lambda line: (line.box[1], line.box[0]))
        return OCRResult(lines, w, h, self.name, round((time.perf_counter() - start) * 1000))


def _clean_block_text(text: str) -> str:
    """Drop SentencePiece word markers and blank lines from recognizer output."""
    text = text.replace("\u2581", " ")
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _allow_models_without_hub_kernels() -> None:
    """Skip transformers' optional `kernels` package requirement.

    transformers 5.x refuses to load a model unless the `kernels` package is
    importable, but that package ships a Rust extension (kernels._rust) which
    some Windows Application Control policies block outright. IndicOCR's RT-DETR
    layout model is plain PyTorch and never uses hub kernels, so the check is
    disabled instead of making the whole model unusable.
    """
    try:
        from transformers.modeling_utils import PreTrainedModel

        PreTrainedModel.set_use_kernels = lambda self, *args, **kwargs: None
    except Exception:  # noqa: BLE001 - older transformers has no such method
        pass


def merge_words(words: list[dict], min_confidence: float) -> list[TextLine]:
    """Merge boxes when vertical overlap > half the shorter box and gap is modest."""
    groups: list[list[dict]] = []
    for word in sorted(words, key=lambda item: (item["box"][1], item["box"][0])):
        x, y, w, h = word["box"]
        best = None
        for group in groups:
            gx, gy, gw, gh = _union([item["box"] for item in group])
            overlap = max(0, min(y + h, gy + gh) - max(y, gy))
            gap = x - (gx + gw)
            if overlap > 0.5 * min(h, gh) and gap < 2.5 * max(h, gh):
                best = group
                break
        if best is None:
            groups.append([word])
        else:
            best.append(word)

    lines = []
    for group in groups:
        group.sort(key=lambda item: item["box"][0])
        text = " ".join(item["text"] for item in group).strip()
        confidence = sum(item["confidence"] for item in group) / len(group)
        if contains_kannada(text) and confidence >= min_confidence and len(text.replace(" ", "")) > 1:
            lines.append(TextLine(text, _union([item["box"] for item in group]), round(confidence, 1)))
    return sorted(lines, key=lambda line: (line.box[1], line.box[0]))


def _union(boxes):
    left = min(box[0] for box in boxes); top = min(box[1] for box in boxes)
    right = max(box[0] + box[2] for box in boxes); bottom = max(box[1] + box[3] for box in boxes)
    return left, top, right - left, bottom - top


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False
