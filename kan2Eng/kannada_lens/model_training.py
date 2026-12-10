"""Train and persist the traditional-ML handwriting classifiers.

Pipeline: glyph -> HOG features -> (optional PCA) -> SVM / KNN / Random Forest.

Split policy: when the dataset carries writer ids, `GroupShuffleSplit` keeps a
writer's handwriting entirely on one side of the split. Without writer metadata
the split is stratified by class. PCA is fitted inside the scikit-learn pipeline,
so it only ever sees training data and cannot leak test information.

Training is explicit: it refuses to run without a labelled dataset, and the
manifest records real measured metrics. The app never retrains at import time.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from .dataset_loader import Dataset
from .feature_extraction import (
    CELL_SIZE,
    CHAR_SIZE,
    augment_glyphs,
    feature_matrix,
)
from .model_evaluation import evaluate_classifier

PCA_COMPONENTS = 128
MODEL_FILENAMES = {
    "svm": "svm_hog",
    "knn": "knn_hog",
    "random_forest": "random_forest_hog",
}
MODEL_LABELS = {
    "svm": "SVM",
    "knn": "KNN",
    "random_forest": "Random Forest",
}
# SVM is the recognizer; KNN and Random Forest are trained on the same features
# so the comparison is like for like. The app combines the three into one engine.
PRIMARY_KIND = "svm"
COMPARISON_KINDS = ("knn", "random_forest")
MODEL_KINDS = (PRIMARY_KIND, *COMPARISON_KINDS)


@dataclass
class TrainedModel:
    kind: str
    variant: str
    estimator: Pipeline
    metrics: dict
    train_seconds: float
    path: Path


def build_estimator(
    kind: str,
    pca: bool,
    seed: int = 0,
    probability: bool = True,
    pca_components: int = PCA_COMPONENTS,
) -> Pipeline:
    """Return an unfitted pipeline for one algorithm (+ optional PCA).

    `pca_components` is clamped by the caller to the training-set size: a PCA
    asking for more components than samples cannot be fitted.
    """
    if kind == "svm":
        classifier = SVC(
            kernel="rbf", C=10.0, gamma="scale",
            probability=probability, class_weight="balanced", random_state=seed,
        )
    elif kind == "knn":
        classifier = KNeighborsClassifier(n_neighbors=3, weights="distance", n_jobs=-1)
    elif kind == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=200, random_state=seed, n_jobs=-1,
            class_weight="balanced_subsample",
        )
    else:
        raise ValueError(
            f"Unknown classifier '{kind}'. Use one of: {', '.join(MODEL_KINDS)}."
        )

    steps = []
    if pca:
        steps.append(("pca", PCA(n_components=pca_components, svd_solver="randomized", random_state=seed)))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def split_dataset(
    y: np.ndarray, writers: np.ndarray, test_size: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return train/test indices, grouped by writer when writer ids exist."""
    indices = np.arange(len(y))
    unique_writers = {writer for writer in writers if writer}
    if unique_writers and len(unique_writers) > 1:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_index, test_index = next(splitter.split(indices, y, groups=writers))
        return train_index, test_index, "grouped by writer"

    counts = np.unique(y, return_counts=True)[1]
    stratify = y if counts.min() >= 2 else None
    train_index, test_index = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=stratify
    )
    return train_index, test_index, "stratified by class"


def train_models(
    dataset: Dataset,
    models_dir: str | Path = "models",
    kinds: tuple[str, ...] = MODEL_KINDS,
    use_pca: bool = True,
    augment: int = 2,
    test_size: float = 0.2,
    seed: int = 0,
    svm_probabilities: bool = True,
    write_manifest: bool = True,
) -> dict:
    """Train every variant, evaluate on the held-out split and save the models."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    labels_present = np.unique(dataset.y)
    if len(labels_present) < 2:
        raise ValueError("Training needs at least two character classes.")

    started = time.perf_counter()
    features = feature_matrix(dataset.X)
    feature_seconds = time.perf_counter() - started

    train_index, test_index, strategy = split_dataset(dataset.y, dataset.writers, test_size, seed)
    train_glyphs = dataset.X[train_index]
    y_train = dataset.y[train_index]
    augment = max(0, int(augment))
    if augment:
        # Copies come from the *training* glyphs only, made after the split, so a
        # variant of a test glyph can never reach the model.
        extra = augment_glyphs(train_glyphs, copies=augment, seed=seed)[len(train_glyphs):]
        train_glyphs = np.concatenate([train_glyphs, extra])
        y_train = np.concatenate([y_train] + [y_train] * augment)
    X_train, X_test = feature_matrix(train_glyphs), features[test_index]
    y_test = dataset.y[test_index]
    pca_components = max(2, min(PCA_COMPONENTS, len(X_train) - 1, X_train.shape[1]))

    results: dict[str, TrainedModel] = {}
    for kind in kinds:
        for pca in ((False, True) if use_pca else (False,)):
            variant = f"{MODEL_FILENAMES[kind]}{'_pca' if pca else ''}"
            estimator = build_estimator(
                kind, pca, seed, probability=svm_probabilities,
                pca_components=pca_components,
            )
            fit_started = time.perf_counter()
            estimator.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - fit_started
            metrics = evaluate_classifier(estimator, X_test, y_test)
            path = models_dir / f"{variant}.joblib"
            joblib.dump(
                {
                    "estimator": estimator,
                    "kind": kind,
                    "pca": pca,
                    "image_side": CHAR_SIZE,
                    "cell_size": CELL_SIZE,
                    "labels": list(labels_present),
                },
                path,
                compress=3,
            )
            results[variant] = TrainedModel(kind, variant, estimator, metrics, fit_seconds, path)
            print(
                f"  {variant:<22} accuracy {metrics['accuracy']:.4f}  "
                f"train {fit_seconds:.2f}s  predict {metrics['predict_ms_per_sample']:.3f} ms/glyph"
            )

    pca_artifact = None
    pca_variants = [variant for variant in results if results[variant].estimator.steps[0][0] == "pca"]
    if pca_variants:
        best_pca = max(pca_variants, key=lambda name: results[name].metrics["accuracy"])
        pca_artifact = results[best_pca].estimator.named_steps["pca"]
        joblib.dump(
            {"pca": pca_artifact, "source": best_pca, "components": PCA_COMPONENTS},
            models_dir / "pca.joblib",
            compress=3,
        )

    manifest = _build_manifest(
        dataset, results, strategy, test_size, seed,
        feature_seconds, pca_artifact, features.shape[1], len(train_index), len(test_index),
        augment=augment, train_rows=len(X_train),
    )
    if write_manifest:
        (models_dir / "manifest.json").write_text(
            json.dumps(_without_matrices(manifest), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (models_dir / "classes.json").write_text(
            json.dumps(sorted({str(label) for label in labels_present}), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return manifest


def _build_manifest(
    dataset: Dataset,
    results: dict[str, TrainedModel],
    strategy: str,
    test_size: float,
    seed: int,
    feature_seconds: float,
    pca_artifact,
    feature_dimensions: int,
    train_samples: int,
    test_samples: int,
    augment: int = 0,
    train_rows: int | None = None,
) -> dict:
    models = {}
    for variant, trained in results.items():
        metrics = dict(trained.metrics)
        models[variant] = {
            "file": trained.path.name,
            "algorithm": MODEL_LABELS[trained.kind],
            "pca": "pca" in trained.estimator.named_steps,
            "train_seconds": round(trained.train_seconds, 3),
            **metrics,
        }

    best = max(models, key=lambda name: models[name]["accuracy"])
    return {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": dataset.summary(),
        "split": {
            "strategy": strategy,
            "test_size": test_size,
            "seed": seed,
            "train_samples": int(train_samples),
            "train_rows": int(train_rows if train_rows is not None else train_samples),
            "test_samples": int(test_samples),
        },
        "features": {
            "type": "HOG",
            "image_side": CHAR_SIZE,
            "cell_size": CELL_SIZE,
            "block_cells": 2,
            "orientation_bins": 9,
            "dimensions": int(feature_dimensions),
            "augmentations_per_glyph": int(augment),
            "extraction_seconds": round(feature_seconds, 3),
        },
        "pca": (
            {
                "components": int(pca_artifact.n_components_),
                "explained_variance_ratio": round(float(pca_artifact.explained_variance_ratio_.sum()), 4),
            }
            if pca_artifact is not None
            else None
        ),
        "models": models,
        "best": {"name": best, "accuracy": models[best]["accuracy"]},
        "classes": len(dataset.per_class),
        "note": "Metrics are measured on the held-out split recorded above.",
    }


def _without_matrices(manifest: dict) -> dict:
    """Copy of the manifest with confusion matrices removed.

    A 657-class matrix is hundreds of thousands of integers; the evaluation
    script writes each one to its own CSV instead of bloating manifest.json.
    """
    slim = json.loads(json.dumps(manifest))
    for entry in slim.get("models", {}).values():
        if entry.pop("confusion_matrix", None) is not None:
            entry["confusion_matrix_file"] = "see evaluation/results/"
    return slim
