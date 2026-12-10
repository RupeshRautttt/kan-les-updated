"""Train the traditional-ML Kannada handwriting classifiers.

Usage (from the project root)::

    python scripts/train_ml_models.py --dataset data/kannada-chars

    # dataset with writer metadata, so the split can be writer-independent
    python scripts/train_ml_models.py --dataset data/kannada-chars \
        --labels-csv data/kannada-chars/labels.csv

The script refuses to invent data: with no dataset it explains the required
layout from DATASET.md and exits non-zero. Every metric it prints is measured on
the held-out split it reports.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kannada_lens.dataset_loader import DatasetError, load_dataset  # noqa: E402
from kannada_lens.model_training import train_models  # noqa: E402

MISSING_DATA_HELP = """\
No labelled Kannada handwriting dataset was found, so no model was trained.

Put the dataset in one of these layouts (full details in DATASET.md):

  A) one folder per character
       data/kannada-chars/<character>/<image>.png

  B) a CSV index (use this when you have writer ids)
       data/kannada-chars/images/*.png
       data/kannada-chars/labels.csv   with header: image,label,writer

Suitable public datasets are listed in DATASET.md. Accuracy is only reported
after real training on that data; nothing here invents a score.
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "kannada-chars")
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit-per-class", type=int, default=None,
                        help="Cap images per class for a quick experiment.")
    parser.add_argument("--no-pca", action="store_true", help="Skip the PCA variants.")
    parser.add_argument("--augment", type=int, default=2,
                        help="Extra shifted/rotated copies of every training glyph "
                             "(0 disables). Test glyphs are never augmented.")
    parser.add_argument("--no-svm-probabilities", action="store_true",
                        help="Faster SVM training, but no per-character confidence.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        dataset = load_dataset(args.dataset, args.labels_csv, limit_per_class=args.limit_per_class)
    except DatasetError as exc:
        print(f"\n{exc}\n\n{MISSING_DATA_HELP}", file=sys.stderr)
        return 2

    summary = dataset.summary()
    print("Dataset")
    print(f"  root       : {summary['root']}")
    print(f"  samples    : {summary['samples']}")
    print(f"  classes    : {summary['classes']}")
    print(f"  writers    : {summary['writers']}")
    print(f"  skipped    : {summary['skipped']}")
    print("\nTraining (HOG features, optional PCA, held-out split)")
    manifest = train_models(
        dataset,
        models_dir=args.models,
        use_pca=not args.no_pca,
        test_size=args.test_size,
        seed=args.seed,
        svm_probabilities=not args.no_svm_probabilities,
        augment=max(0, args.augment),
    )

    split = manifest["split"]
    print(f"\nSplit: {split['strategy']} · {split['train_samples']} train / {split['test_samples']} test")
    print(f"Augmentation: {manifest['features']['augmentations_per_glyph']} extra copies "
          f"of each training glyph ({split['train_rows']} training rows in total)")
    print(f"\nBest model: {manifest['best']['name']} (accuracy {manifest['best']['accuracy']:.4f})")
    print(f"Manifest   : {args.models / 'manifest.json'}")
    print(f"Classes    : {args.models / 'classes.json'}")
    print("\nNext: restart the Flask app; the ML engines become the default recognizers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
