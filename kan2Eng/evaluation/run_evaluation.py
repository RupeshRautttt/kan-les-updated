"""Compare every available OCR engine and isolate translation with perfect OCR input."""
import csv
import json
from pathlib import Path
import cv2
from evaluation.metrics import score
from kannada_lens.preprocess import prepare_image
from kannada_lens.service import VisionService


def run(dataset: Path, output: Path) -> None:
    service = VisionService()
    rows = []
    for metadata_file in dataset.glob("*.json"):
        item = json.loads(metadata_file.read_text(encoding="utf-8"))
        image = cv2.imread(str(dataset / item["image"]))
        for contrast in (False, True):
            prepared, _ = prepare_image(image, 2400, enhance_contrast=contrast)
            for name, engine in service.engines.items():
                result = engine.recognize(prepared)
                recognized = " ".join(line.text for line in result.lines)
                translated, _ = service.translator.translate([recognized] if recognized else [])
                values = score(item["kannada"], recognized, item["english"], translated[0] if translated else "")
                rows.append({"image": item["image"], "engine": name, "contrast": contrast, **values})
        # Perfect OCR input separates translation error from OCR propagation.
        perfect, _ = service.translator.translate([item["kannada"]])
        values = score(item["kannada"], item["kannada"], item["english"], perfect[0])
        rows.append({"image": item["image"], "engine": "perfect_ocr", "contrast": False, **values})
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    print(f"Wrote {len(rows)} measurements to {output}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("evaluation-results.csv"))
    args = parser.parse_args()
    run(args.dataset, args.output)
