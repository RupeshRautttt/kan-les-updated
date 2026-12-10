"""Matplotlib graphs for the classifier comparison.

Every series comes from the measured manifest produced by training. Nothing is
smoothed or invented; if a model is missing, its bar is simply missing.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display needed on a server or in WSL
import matplotlib.pyplot as plt  # noqa: E402

BAR_COLOR = "#2f7d64"
PCA_COLOR = "#c58b3a"
GRID = "#d7ded9"
KANNADA_FONTS = ("Noto Sans Kannada", "Nirmala UI", "Tunga", "Kannada Sangam MN")


def _kannada_family() -> list[str]:
    """Font stack for axis labels so Kannada class names are not tofu boxes."""
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    stack = [name for name in KANNADA_FONTS if name in installed]
    return stack + ["DejaVu Sans"]


def generate_all(manifest: dict, out_dir: str | Path) -> list[Path]:
    """Write every comparison figure and return the created paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    models = manifest.get("models", {})
    if not models:
        return written

    written.append(_bar(models, "accuracy", "Accuracy", "accuracy.png", out_dir))
    written.append(_bar(models, "f1_macro", "Macro F1", "f1_macro.png", out_dir))
    written.append(_bar(models, "train_seconds", "Training time (s)", "training_time.png", out_dir))
    written.append(_bar(models, "predict_ms_per_sample", "Prediction time (ms/glyph)", "prediction_time.png", out_dir))

    pca_plot = _pca_comparison(models, out_dir)
    if pca_plot:
        written.append(pca_plot)

    # One confusion matrix per classifier, so SVM, KNN and Random Forest can be
    # compared class by class and not only by a single accuracy number.
    for name in models:
        if "confusion_matrix" not in models[name]:
            continue
        confusion = _confusion(models[name], name, out_dir)
        if confusion:
            written.append(confusion)
    return written


def _bar(models: dict, key: str, title: str, filename: str, out_dir: Path) -> Path:
    names = list(models)
    values = [models[name].get(key, 0) or 0 for name in names]
    colors = [PCA_COLOR if models[name].get("pca") else BAR_COLOR for name in names]

    figure, axis = plt.subplots(figsize=(max(7, 1.1 * len(names) + 3), 4.2), dpi=150)
    bars = axis.bar(names, values, color=colors, width=0.62)
    axis.set_title(f"{title} by classifier", fontsize=12, pad=12)
    axis.set_ylabel(title)
    axis.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.8)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.tick_params(axis="x", rotation=28)
    for bar, value in zip(bars, values):
        axis.annotate(
            f"{value:.3f}" if value < 10 else f"{value:.1f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center", va="bottom", fontsize=8,
        )
    figure.tight_layout()
    path = out_dir / filename
    figure.savefig(path)
    plt.close(figure)
    return path


def _pca_comparison(models: dict, out_dir: Path) -> Path | None:
    """Grouped bars: each algorithm with and without PCA."""
    pairs: dict[str, dict[str, float]] = {}
    for name, entry in models.items():
        algorithm = entry.get("algorithm", name)
        key = "with PCA" if entry.get("pca") else "without PCA"
        pairs.setdefault(algorithm, {})[key] = entry.get("accuracy", 0)
    if not pairs:
        return None

    algorithms = list(pairs)
    figure, axis = plt.subplots(figsize=(max(6, 1.5 * len(algorithms) + 3), 4.2), dpi=150)
    width = 0.34
    without = [pairs[item].get("without PCA", 0) for item in algorithms]
    with_pca = [pairs[item].get("with PCA", 0) for item in algorithms]
    positions = range(len(algorithms))
    axis.bar([p - width / 2 for p in positions], without, width, label="without PCA", color=BAR_COLOR)
    axis.bar([p + width / 2 for p in positions], with_pca, width, label="with PCA", color=PCA_COLOR)
    axis.set_xticks(list(positions))
    axis.set_xticklabels(algorithms, rotation=18)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Accuracy")
    axis.set_title("Effect of PCA on accuracy", fontsize=12, pad=12)
    axis.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.8)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.legend(frameon=False)
    figure.tight_layout()
    path = out_dir / "pca_comparison.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def _confusion(entry: dict, name: str, out_dir: Path) -> Path | None:
    matrix = entry.get("confusion_matrix")
    labels = entry.get("labels") or []
    if not matrix or not labels or len(labels) > 60:
        return None

    family = _kannada_family()
    size = max(5.0, min(16.0, 0.24 * len(labels) + 3))
    figure, axis = plt.subplots(figsize=(size, size), dpi=140)
    image = axis.imshow(matrix, cmap="YlGn", interpolation="nearest")
    axis.set_title(f"Confusion matrix — {name}", fontsize=11, pad=10)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_xticks(range(len(labels)))
    axis.set_yticks(range(len(labels)))
    axis.set_xticklabels(labels, rotation=90, fontsize=7, fontfamily=family)
    axis.set_yticklabels(labels, fontsize=7, fontfamily=family)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    path = out_dir / f"confusion_{name}.png"
    figure.savefig(path)
    plt.close(figure)
    return path
