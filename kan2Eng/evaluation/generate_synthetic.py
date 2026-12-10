"""Render shaped Kannada with Pillow/RAQM, then add realistic camera degradation."""
from pathlib import Path
import random
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

SENTENCES = [
    "ಬೆಂಗಳೂರು ನಗರ", "ಮುಂದಿನ ನಿಲ್ದಾಣ ಮೈಸೂರು ರಸ್ತೆ", "ದಯವಿಟ್ಟು ನಿಧಾನವಾಗಿ ಚಲಿಸಿ",
    "ಸಾರ್ವಜನಿಕ ಗ್ರಂಥಾಲಯ", "ಶುದ್ಧ ಕುಡಿಯುವ ನೀರು", "ಇಲ್ಲಿ ವಾಹನ ನಿಲುಗಡೆ ಮಾಡಬೇಡಿ",
]


def generate(out: Path, font_path: Path) -> None:
    if not features.check("raqm"):
        raise RuntimeError("Pillow must include libraqm for proper Kannada shaping.")
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(str(font_path), 58, layout_engine=ImageFont.Layout.RAQM)
    for i, text in enumerate(SENTENCES):
        image = Image.new("RGB", (1200, 260), "white")
        ImageDraw.Draw(image).text((55, 80), text, font=font, fill="#101816", language="kn")
        array = np.array(image)
        angle = random.uniform(-5, 5)
        matrix = cv2.getRotationMatrix2D((600, 130), angle, 1)
        array = cv2.warpAffine(array, matrix, (1200, 260), borderValue=(255, 255, 255))
        if i % 2:
            array = cv2.GaussianBlur(array, (5, 5), random.uniform(.7, 1.5))
        noise = np.random.normal(0, random.uniform(2, 12), array.shape).astype(np.int16)
        array = np.clip(array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        cv2.imwrite(str(out / f"{i:03d}.jpg"), cv2.cvtColor(array, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, random.randint(55, 88)])
        (out / f"{i:03d}.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--font", required=True, type=Path)
    parser.add_argument("--out", default=Path("evaluation/synthetic"), type=Path)
    args = parser.parse_args()
    generate(args.out, args.font)
