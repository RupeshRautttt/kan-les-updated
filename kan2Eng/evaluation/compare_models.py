"""Run the traditional-ML experiment: train, compare, save results and graphs.

    python -m evaluation.compare_models --dataset data/kannada-chars

Outputs, all under evaluation/results/:

    comparison.json           metrics, split details, timings, feature config
    comparison.csv            one row per classifier for spreadsheets
    confusion_<model>.csv     full confusion matrix per classifier
    accuracy.png, f1_macro.png, training_time.png, prediction_time.png,
    pca_comparison.png, confusion_<model>.png (one per classifier)

Nothing is reported unless it was measured on the held-out split recorded in the
JSON. Without a dataset the script exits with instructions and writes nothing.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kannada_lens.dataset_loader import DatasetError, load_dataset  # noqa: E402
from kannada_lens.model_training import train_models  # noqa: E402

from .generate_graphs import generate_all  # noqa: E402

CSV_COLUMNS = [
    "model", "algorithm", "pca", "accuracy", "precision_macro", "recall_macro",
    "f1_macro", "precision_weighted", "recall_weighted", "f1_weighted",
    "train_seconds", "predict_ms_per_sample", "test_samples",
]


def run(
    dataset_path: Path,
    labels_csv: Path | None,
    models_dir: Path,
    out_dir: Path,
    test_size: float,
    seed: int,
    limit_per_class: int | None,
    no_pca: bool,
    augment: int = 2,
) -> dict:
    dataset = load_dataset(dataset_path, labels_csv, limit_per_class=limit_per_class)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = train_models(
        dataset,
        models_dir=models_dir,
        use_pca=not no_pca,
        test_size=test_size,
        seed=seed,
        augment=max(0, augment),
    )

    comparison = {
        "dataset": manifest["dataset"],
        "split": manifest["split"],
        "features": manifest["features"],
        "pca": manifest["pca"],
        "best": manifest["best"],
        "models": {
            name: {key: value for key, value in entry.items() if key != "confusion_matrix"}
            for name, entry in manifest["models"].items()
        },
    }
    (out_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with (out_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for name, entry in manifest["models"].items():
            writer.writerow({
                "model": name,
                "algorithm": entry.get("algorithm", ""),
                "pca": entry.get("pca", False),
                **{key: entry.get(key, "") for key in CSV_COLUMNS[3:]},
            })

    for name, entry in manifest["models"].items():
        matrix = entry.get("confusion_matrix")
        if not matrix:
            continue
        with (out_dir / f"confusion_{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["true\\predicted", *entry.get("labels", [])])
            for label, row in zip(entry.get("labels", []), matrix):
                writer.writerow([label, *row])

    graphs = generate_all(manifest, out_dir)
    leaderboard = write_leaderboard(manifest, out_dir)
    ranked = sorted(
        manifest["models"].items(),
        key=lambda item: (-item[1].get("f1_macro", 0.0), -item[1].get("accuracy", 0.0)),
    )
    print(f"Wrote comparison.json, comparison.csv, {leaderboard.name} and "
          f"{len(graphs)} graph(s) to {out_dir}")
    print("\nTop classical models on the held-out split:")
    for rank, (name, entry) in enumerate(ranked[:3], start=1):
        print(f"  {rank}. {name:<22} accuracy {entry['accuracy']:.4f}  macro F1 {entry['f1_macro']:.4f}")
    return manifest


def write_leaderboard(manifest: dict, out_dir: Path) -> Path:
    """Rank every trained classifier by macro F1 and write leaderboard.md."""
    split = manifest["split"]
    features = manifest["features"]
    ranked = sorted(
        manifest["models"].items(),
        key=lambda item: (-item[1].get("f1_macro", 0.0), -item[1].get("accuracy", 0.0)),
    )
    lines = [
        "# Classical model leaderboard",
        "",
        "Numbers below are measured on the held-out split recorded in "
        "`comparison.json`; nothing here is estimated.",
        "",
        f"- Split: {split['strategy']}, {split['train_samples']} training glyphs "
        f"({split['train_rows']} rows after augmentation) / {split['test_samples']} test glyphs",
        f"- Features: HOG, {features['dimensions']} dimensions, "
        f"{features['augmentations_per_glyph']} augmentation copies per training glyph",
        f"- Classes: {manifest['classes']}",
        "",
        "| rank | model | algorithm | PCA | accuracy | macro F1 | train (s) | ms/glyph |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, (name, entry) in enumerate(ranked, start=1):
        lines.append(
            f"| {rank} | `{name}` | {entry.get('algorithm', '')} | "
            f"{'yes' if entry.get('pca') else 'no'} | {entry.get('accuracy', 0):.4f} | "
            f"{entry.get('f1_macro', 0):.4f} | {entry.get('train_seconds', 0):.2f} | "
            f"{entry.get('predict_ms_per_sample', 0):.3f} |"
        )
    lines += [
        "",
        "## Comparing against the neural baselines",
        "",
        "The table covers the classical classifiers only. To put IndicOCR and "
        "Tesseract on the same terms, use `evaluation/run_evaluation.py` with a "
        "folder of pages that have `image`, `kannada` and `english` in a JSON file "
        "next to each image. It reports CER/WER for each engine and BLEU/chrF for "
        "the translation, so recognition and translation error stay separate.",
        "",
    ]
    path = out_dir / "leaderboard.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "kannada-chars")
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--out", type=Path, default=ROOT / "evaluation" / "results")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit-per-class", type=int, default=None)
    parser.add_argument("--no-pca", action="store_true")
    parser.add_argument("--augment", type=int, default=2,
                        help="Extra shifted/rotated copies of every training glyph (0 disables).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(
            args.dataset, args.labels_csv, args.models, args.out,
            args.test_size, args.seed, args.limit_per_class, args.no_pca, args.augment,
        )
    except DatasetError as exc:
        print(f"\n{exc}\n\nRun scripts/train_ml_models.py --help for the dataset layout.",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
