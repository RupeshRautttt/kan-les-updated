"""Download reproducible tessdata_best files into the bundled tessdata folder."""
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "tessdata"
BASE = "https://github.com/tesseract-ocr/tessdata_best/raw/main"

DEST.mkdir(exist_ok=True)
for language in ("kan", "eng"):
    target = DEST / f"{language}.traineddata"
    if target.exists():
        print(f"Already present: {target}")
        continue
    print(f"Downloading {language}.traineddata…")
    with urlopen(f"{BASE}/{language}.traineddata", timeout=120) as response:
        target.write_bytes(response.read())
    print(f"Saved {target} ({target.stat().st_size / 1_000_000:.1f} MB)")
