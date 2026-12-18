"""
End-to-end training, preprocessing, evaluation, and visualization pipeline for
the Handwritten Digit Recognition System (MNIST Dataset).

Run directly from the command line to train all models, generate evaluation
charts, and persist trained artifacts:
    python run_training.py
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageOps
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sns.set_theme(style="whitegrid")


@dataclass
class DatasetSummary:
    """Summary statistics computed during MNIST loading and cleaning."""

    train_samples: int
    test_samples: int
    num_features: int
    missing_values_train: int
    missing_values_test: int
    duplicate_rows_train: int
    pixel_min: float
    pixel_max: float
    class_counts_train: dict[int, int]
    class_counts_test: dict[int, int]


def resolve_mnist_csv_paths(dataset_dir: str = ".") -> tuple[str, str]:
    """Locate MNIST train and test CSV files in project root or dataset_dir."""
    candidates = [
        (
            "Handwritten Digit Recognition System_train.csv",
            "Handwritten Digit Recognition System_test.csv",
        ),
        ("mnist_train.csv", "mnist_test.csv"),
        (
            os.path.join(dataset_dir, "mnist_train.csv"),
            os.path.join(dataset_dir, "mnist_test.csv"),
        ),
        (
            os.path.join("dataset", "mnist_train.csv"),
            os.path.join("dataset", "mnist_test.csv"),
        ),
    ]
    for train_path, test_path in candidates:
        if os.path.exists(train_path) and os.path.exists(test_path):
            return train_path, test_path

    # Fallback: match any *_train.csv / *_test.csv pair in root or dataset_dir
    for search_dir in (".", dataset_dir, "dataset"):
        if os.path.isdir(search_dir):
            files = sorted(os.listdir(search_dir))
            train_matches = [f for f in files if f.lower().endswith("_train.csv")]
            test_matches = [f for f in files if f.lower().endswith("_test.csv")]
            if train_matches and test_matches:
                return (
                    os.path.join(search_dir, train_matches[0]),
                    os.path.join(search_dir, test_matches[0]),
                )

    raise FileNotFoundError(
        "MNIST CSV files not found. Expected 'mnist_train.csv' and 'mnist_test.csv' "
        "(or 'Handwritten Digit Recognition System_train.csv' / '_test.csv') "
        f"in the project root or '{dataset_dir}/'."
    )


def load_and_preprocess_mnist(
    dataset_dir: str = ".",
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    DatasetSummary,
]:
    """Load MNIST CSV files, clean data, normalize pixels, and prepare model inputs."""
    train_path, test_path = resolve_mnist_csv_paths(dataset_dir)
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    missing_train = int(train_df.isna().sum().sum())
    missing_test = int(test_df.isna().sum().sum())
    duplicate_train = int(train_df.duplicated().sum())

    if missing_train > 0:
        train_df = train_df.dropna().reset_index(drop=True)
    if missing_test > 0:
        test_df = test_df.dropna().reset_index(drop=True)

    label_col_train = "label" if "label" in train_df.columns else train_df.columns[0]
    label_col_test = "label" if "label" in test_df.columns else test_df.columns[0]

    y_train = train_df[label_col_train].to_numpy(dtype=np.int64)
    y_test = test_df[label_col_test].to_numpy(dtype=np.int64)

    valid_train = (y_train >= 0) & (y_train <= 9)
    valid_test = (y_test >= 0) & (y_test <= 9)

    X_train_raw = train_df.drop(columns=[label_col_train]).to_numpy(dtype=np.float32)[valid_train]
    X_test_raw = test_df.drop(columns=[label_col_test]).to_numpy(dtype=np.float32)[valid_test]
    y_train = y_train[valid_train]
    y_test = y_test[valid_test]

    X_train_raw = np.clip(X_train_raw, 0.0, 255.0)
    X_test_raw = np.clip(X_test_raw, 0.0, 255.0)

    X_train_flat = X_train_raw / 255.0
    X_test_flat = X_test_raw / 255.0
    X_train_cnn = X_train_flat.reshape(-1, 28, 28, 1)
    X_test_cnn = X_test_flat.reshape(-1, 28, 28, 1)

    train_counts = {int(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))}
    test_counts = {int(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))}

    summary = DatasetSummary(
        train_samples=int(X_train_flat.shape[0]),
        test_samples=int(X_test_flat.shape[0]),
        num_features=int(X_train_flat.shape[1]),
        missing_values_train=missing_train,
        missing_values_test=missing_test,
        duplicate_rows_train=duplicate_train,
        pixel_min=float(X_train_flat.min()),
        pixel_max=float(X_train_flat.max()),
        class_counts_train=train_counts,
        class_counts_test=test_counts,
    )
    return X_train_flat, X_test_flat, X_train_cnn, X_test_cnn, y_train, y_test, summary


def _composite_alpha_on_white(image: Image.Image) -> Image.Image:
    """Composite RGBA/LA/palette-transparency images onto a solid white background."""
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("L")
    return image.convert("L")


def _center_of_mass(arr: np.ndarray) -> tuple[float, float]:
    """Compute intensity-weighted (y, x) center of mass of a 2D grayscale array."""
    total = float(arr.sum())
    if total <= 1e-6:
        h, w = arr.shape
        return h / 2.0, w / 2.0
    y_idx, x_idx = np.indices(arr.shape)
    return float((y_idx * arr).sum() / total), float((x_idx * arr).sum() / total)


def preprocess_digit_image(
    image: Image.Image | np.ndarray,
    is_canvas: bool = False,
) -> dict[str, Any]:
    """Convert an uploaded image or canvas array into MNIST-compatible 28x28 inputs."""
    if isinstance(image, np.ndarray):
        arr_in = image.astype(np.uint8)
        if arr_in.ndim == 3 and arr_in.shape[2] == 4:
            pil_img = Image.fromarray(arr_in, mode="RGBA")
        elif arr_in.ndim == 3 and arr_in.shape[2] == 3:
            pil_img = Image.fromarray(arr_in, mode="RGB")
        else:
            pil_img = Image.fromarray(arr_in.squeeze(), mode="L")
    else:
        pil_img = image

    if is_canvas:
        if pil_img.mode in ("RGBA", "LA"):
            rgba = pil_img.convert("RGBA")
            black_bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            gray_img = Image.alpha_composite(black_bg, rgba).convert("L")
        else:
            gray_img = pil_img.convert("L")
        inverted = False
    else:
        gray_img = _composite_alpha_on_white(pil_img)
        gray_img = ImageOps.exif_transpose(gray_img)
        arr_raw = np.asarray(gray_img, dtype=np.float32)
        border_pixels = np.concatenate(
            [arr_raw[0, :], arr_raw[-1, :], arr_raw[:, 0], arr_raw[:, -1]]
        )
        inverted = float(np.median(border_pixels)) > 127.0
        if inverted:
            gray_img = ImageOps.invert(gray_img)

    arr = np.asarray(gray_img, dtype=np.float32)
    if not is_canvas:
        bg_floor = float(np.percentile(arr, 40))
        arr = np.clip(arr - bg_floor, 0.0, 255.0)
        max_val = float(arr.max())
        if max_val > 0:
            arr = (arr / max_val) * 255.0
        arr[arr < 30.0] = 0.0

    foreground_mask = arr > 20.0
    if not np.any(foreground_mask):
        zeros_u8 = np.zeros((28, 28), dtype=np.uint8)
        zeros_f32 = np.zeros((1, 784), dtype=np.float32)
        return {
            "is_empty": True,
            "display_28x28": zeros_u8,
            "flat_input": zeros_f32,
            "cnn_input": zeros_f32.reshape(1, 28, 28, 1),
            "inverted": inverted,
        }

    ys, xs = np.where(foreground_mask)
    cropped = arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    crop_h, crop_w = cropped.shape
    scale = 20.0 / max(crop_h, crop_w)
    new_h = max(1, int(round(crop_h * scale)))
    new_w = max(1, int(round(crop_w * scale)))

    resized_pil = Image.fromarray(np.clip(cropped, 0, 255).astype(np.uint8), mode="L").resize(
        (new_w, new_h), Image.Resampling.LANCZOS
    )
    resized = np.asarray(resized_pil, dtype=np.float32)

    canvas = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized

    cy, cx = _center_of_mass(canvas)
    shift_y = int(round(14.0 - cy))
    shift_x = int(round(14.0 - cx))

    shifted = np.zeros((28, 28), dtype=np.float32)
    src_y_start = max(0, -shift_y)
    src_y_end = min(28, 28 - shift_y)
    src_x_start = max(0, -shift_x)
    src_x_end = min(28, 28 - shift_x)
    dst_y_start = max(0, shift_y)
    dst_y_end = dst_y_start + (src_y_end - src_y_start)
    dst_x_start = max(0, shift_x)
    dst_x_end = dst_x_start + (src_x_end - src_x_start)

    if src_y_end > src_y_start and src_x_end > src_x_start:
        shifted[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = canvas[
            src_y_start:src_y_end, src_x_start:src_x_end
        ]
    else:
        shifted = canvas

    peak = float(shifted.max())
    if peak > 0:
        shifted = np.clip((shifted / peak) * 255.0, 0.0, 255.0)

    display_u8 = shifted.astype(np.uint8)
    normalized = (shifted / 255.0).astype(np.float32)
    return {
        "is_empty": False,
        "display_28x28": display_u8,
        "flat_input": normalized.reshape(1, 784),
        "cnn_input": normalized.reshape(1, 28, 28, 1),
        "inverted": inverted,
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1 Score, report, and confusion matrix."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(10))).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=list(range(10)), output_dict=True, zero_division=0
        ),
    }


def plot_digit_samples(X_flat: np.ndarray, y: np.ndarray, output_path: str, samples_per_digit: int = 2) -> None:
    """Plot a grid of sample handwritten digits (0-9) from MNIST."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, axes = plt.subplots(samples_per_digit, 10, figsize=(14, 3.4), constrained_layout=True)
    fig.suptitle("MNIST Handwritten Digit Samples (Classes 0–9)", fontsize=14, fontweight="bold")
    for digit in range(10):
        indices = np.where(y == digit)[0][:samples_per_digit]
        for row_idx in range(samples_per_digit):
            ax = axes[row_idx, digit]
            ax.imshow(X_flat[indices[row_idx]].reshape(28, 28), cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(f"Digit {digit}", fontsize=10, fontweight="bold")
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_digit_distribution(y_train: np.ndarray, y_test: np.ndarray, output_path: str) -> None:
    """Plot the class distribution (0-9) for training and testing splits."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    digits = np.arange(10)
    train_counts = [int(np.sum(y_train == d)) for d in digits]
    test_counts = [int(np.sum(y_test == d)) for d in digits]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    palette = sns.color_palette("viridis", 10)

    bars_train = axes[0].bar(digits, train_counts, color=palette, edgecolor="#1f2937", linewidth=0.6)
    axes[0].set_title(f"Training Set Digit Distribution (n = {len(y_train):,})", fontweight="bold")
    axes[0].set_xlabel("Digit Class")
    axes[0].set_ylabel("Number of Images")
    axes[0].set_xticks(digits)
    axes[0].set_ylim(0, max(train_counts) * 1.15)
    for bar, count in zip(bars_train, train_counts):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 90, f"{count:,}", ha="center", va="bottom", fontsize=8.5)

    bars_test = axes[1].bar(digits, test_counts, color=palette, edgecolor="#1f2937", linewidth=0.6)
    axes[1].set_title(f"Testing Set Digit Distribution (n = {len(y_test):,})", fontweight="bold")
    axes[1].set_xlabel("Digit Class")
    axes[1].set_ylabel("Number of Images")
    axes[1].set_xticks(digits)
    axes[1].set_ylim(0, max(test_counts) * 1.15)
    for bar, count in zip(bars_test, test_counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 18, f"{count:,}", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle("MNIST Dataset Class Distribution (70,000 Total Images)", fontsize=14, fontweight="bold")
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray | list[list[int]], model_name: str, output_path: str) -> None:
    """Plot and save an annotated 10x10 confusion matrix heatmap."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 7.5), constrained_layout=True)
    sns.heatmap(
        np.asarray(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        linewidths=0.4,
        linecolor="#e5e7eb",
        xticklabels=list(range(10)),
        yticklabels=list(range(10)),
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name} (MNIST Test Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Digit", fontsize=11)
    ax.set_ylabel("Actual Digit", fontsize=11)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(metrics_rows: list[dict[str, Any]], output_path: str) -> None:
    """Plot grouped bar chart comparing Accuracy, Precision, Recall, and F1 across models."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.DataFrame(metrics_rows)
    melted = df.melt(
        id_vars=["model_name"],
        value_vars=["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"],
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].map(
        {
            "accuracy": "Accuracy",
            "precision_weighted": "Precision",
            "recall_weighted": "Recall",
            "f1_weighted": "F1 Score",
        }
    )
    melted["Percentage"] = melted["Score"] * 100.0

    fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    sns.barplot(
        data=melted,
        x="model_name",
        y="Percentage",
        hue="Metric",
        palette="Set2",
        edgecolor="#1f2937",
        linewidth=0.6,
        ax=ax,
    )
    ax.set_ylim(85, 101.5)
    ax.set_xlabel("Machine Learning Model", fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title("Model Performance Comparison on MNIST Test Set (10,000 Images)", fontsize=13, fontweight="bold")
    ax.legend(title="Evaluation Metric", loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f%%", fontsize=7.5, padding=2)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cnn_training_history(history_dict: dict[str, list[float]], output_path: str) -> None:
    """Plot CNN training and validation accuracy & loss curves."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    epochs = range(1, len(history_dict.get("accuracy", [])) + 1)
    if not epochs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
    axes[0].plot(epochs, [v * 100 for v in history_dict["accuracy"]], marker="o", label="Train Accuracy")
    if "val_accuracy" in history_dict:
        axes[0].plot(epochs, [v * 100 for v in history_dict["val_accuracy"]], marker="s", label="Validation Accuracy")
    axes[0].set_title("CNN Accuracy Over Epochs", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()

    axes[1].plot(epochs, history_dict["loss"], marker="o", label="Train Loss")
    if "val_loss" in history_dict:
        axes[1].plot(epochs, history_dict["val_loss"], marker="s", label="Validation Loss")
    axes[1].set_title("CNN Loss Over Epochs", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparse Categorical Crossentropy")
    axes[1].legend()

    fig.suptitle("Convolutional Neural Network (CNN) Training Progression", fontsize=13, fontweight="bold")
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_evaluation_artifacts(
    results: dict[str, dict[str, Any]],
    summary: DatasetSummary,
    X_train_flat: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    model_dir: str = "model",
    viz_dir: str = "visualizations",
    cnn_history: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Select the best model, persist evaluation tables/JSON, and generate all charts."""
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(viz_dir, exist_ok=True)

    ranked = sorted(
        results.items(),
        key=lambda item: (item[1]["accuracy"], item[1]["f1_weighted"]),
        reverse=True,
    )
    best_key, best_metrics = ranked[0]

    comparison_rows = [
        {
            "model_key": key,
            "model_name": m["model_name"],
            "accuracy": m["accuracy"],
            "precision_weighted": m["precision_weighted"],
            "recall_weighted": m["recall_weighted"],
            "f1_weighted": m["f1_weighted"],
            "precision_macro": m["precision_macro"],
            "recall_macro": m["recall_macro"],
            "f1_macro": m["f1_macro"],
            "training_time_sec": m.get("training_time_sec", 0.0),
            "model_file": m.get("model_file", ""),
        }
        for key, m in ranked
    ]
    pd.DataFrame(comparison_rows).to_csv(os.path.join(model_dir, "metrics_comparison.csv"), index=False)

    plot_digit_samples(X_train_flat, y_train, os.path.join(viz_dir, "digit_samples.png"))
    plot_digit_distribution(y_train, y_test, os.path.join(viz_dir, "digit_distribution.png"))
    plot_model_comparison(comparison_rows, os.path.join(viz_dir, "model_comparison.png"))

    for key, m in results.items():
        plot_confusion_matrix(
            m["confusion_matrix"],
            m["model_name"],
            os.path.join(viz_dir, f"confusion_matrix_{key}.png"),
        )
    plot_confusion_matrix(
        best_metrics["confusion_matrix"],
        f"{best_metrics['model_name']} (Best Model)",
        os.path.join(viz_dir, "confusion_matrix.png"),
    )
    if cnn_history:
        plot_cnn_training_history(cnn_history, os.path.join(viz_dir, "cnn_training_history.png"))

    payload = {
        "best_model_key": best_key,
        "best_model_name": best_metrics["model_name"],
        "best_model_file": best_metrics.get("model_file", ""),
        "dataset_summary": {
            "train_samples": summary.train_samples,
            "test_samples": summary.test_samples,
            "num_features": summary.num_features,
            "missing_values_train": summary.missing_values_train,
            "missing_values_test": summary.missing_values_test,
            "duplicate_rows_train": summary.duplicate_rows_train,
            "pixel_min": summary.pixel_min,
            "pixel_max": summary.pixel_max,
            "class_counts_train": summary.class_counts_train,
            "class_counts_test": summary.class_counts_test,
        },
        "models": results,
    }
    with open(os.path.join(model_dir, "metrics_summary.json"), "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
    return payload


def evaluate_saved_models(
    dataset_dir: str = ".",
    model_dir: str = "model",
    viz_dir: str = "visualizations",
) -> dict[str, Any]:
    """Load saved models from disk and re-evaluate them on the MNIST test set."""
    import tensorflow as tf

    X_train_flat, X_test_flat, _, X_test_cnn, y_train, y_test, summary = load_and_preprocess_mnist(dataset_dir)

    sklearn_specs = [
        ("logistic_regression", "Logistic Regression", "logistic_regression.joblib"),
        ("svm", "Support Vector Machine (SVM)", "svm.joblib"),
        ("random_forest", "Random Forest Classifier", "random_forest.joblib"),
    ]
    existing_times: dict[str, float] = {}
    existing_summary_path = os.path.join(model_dir, "metrics_summary.json")
    if os.path.exists(existing_summary_path):
        with open(existing_summary_path, encoding="utf-8") as fp:
            prev = json.load(fp)
            for k, v in prev.get("models", {}).items():
                existing_times[k] = float(v.get("training_time_sec", 0.0))

    results: dict[str, dict[str, Any]] = {}
    for key, name, filename in sklearn_specs:
        path = os.path.join(model_dir, filename)
        if os.path.exists(path):
            clf = joblib.load(path)
            y_pred = clf.predict(X_test_flat)
            metrics = compute_classification_metrics(y_test, y_pred)
            metrics["model_name"] = name
            metrics["model_file"] = filename
            metrics["training_time_sec"] = existing_times.get(key, 0.0)
            results[key] = metrics

    cnn_path = os.path.join(model_dir, "cnn_model.keras")
    if os.path.exists(cnn_path):
        cnn = tf.keras.models.load_model(cnn_path)
        probs = cnn.predict(X_test_cnn, batch_size=256, verbose=0)
        y_pred = np.argmax(probs, axis=1)
        metrics = compute_classification_metrics(y_test, y_pred)
        metrics["model_name"] = "Convolutional Neural Network (CNN)"
        metrics["model_file"] = "cnn_model.keras"
        metrics["training_time_sec"] = existing_times.get("cnn", 0.0)
        results["cnn"] = metrics

    if not results:
        raise FileNotFoundError(f"No trained models found in '{model_dir}'. Run 'python run_training.py' first.")

    cnn_history = None
    history_path = os.path.join(model_dir, "cnn_history.json")
    if os.path.exists(history_path):
        with open(history_path, encoding="utf-8") as fp:
            cnn_history = json.load(fp)

    return save_evaluation_artifacts(
        results=results,
        summary=summary,
        X_train_flat=X_train_flat,
        y_train=y_train,
        y_test=y_test,
        model_dir=model_dir,
        viz_dir=viz_dir,
        cnn_history=cnn_history,
    )


def build_cnn_model() -> Any:
    """Build a compact, high-accuracy CNN tailored for 28x28 grayscale MNIST digits."""
    import tensorflow as tf

    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(0.06, fill_mode="constant", fill_value=0.0),
            tf.keras.layers.RandomTranslation(0.06, 0.06, fill_mode="constant", fill_value=0.0),
            tf.keras.layers.RandomZoom(0.06, fill_mode="constant", fill_value=0.0),
        ],
        name="mnist_augmentation",
    )

    inputs = tf.keras.Input(shape=(28, 28, 1), name="digit_image")
    x = data_augmentation(inputs)
    for filters in (32, 64):
        x = tf.keras.layers.Conv2D(filters, (3, 3), padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Conv2D(filters, (3, 3), padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D((2, 2))(x)
        x = tf.keras.layers.Dropout(0.25)(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(10, activation="softmax", name="digit_probs")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="mnist_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_all_models(
    dataset_dir: str = ".",
    model_dir: str = "model",
    viz_dir: str = "visualizations",
    cnn_epochs: int = 12,
) -> dict[str, Any]:
    """Run the complete MNIST data preparation, training, evaluation, and saving pipeline."""
    import tensorflow as tf

    np.random.seed(42)
    tf.random.set_seed(42)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(viz_dir, exist_ok=True)

    X_train_flat, X_test_flat, X_train_cnn, X_test_cnn, y_train, y_test, summary = load_and_preprocess_mnist(dataset_dir)
    results: dict[str, dict[str, Any]] = {}

    t0 = time.perf_counter()
    lr_model = LogisticRegression(max_iter=300, solver="lbfgs", tol=1e-3, random_state=42)
    lr_model.fit(X_train_flat, y_train)
    lr_time = time.perf_counter() - t0
    lr_metrics = compute_classification_metrics(y_test, lr_model.predict(X_test_flat))
    lr_metrics.update({"model_name": "Logistic Regression", "model_file": "logistic_regression.joblib", "training_time_sec": round(lr_time, 2)})
    results["logistic_regression"] = lr_metrics
    joblib.dump(lr_model, os.path.join(model_dir, "logistic_regression.joblib"), compress=3)

    t0 = time.perf_counter()
    svm_model = Pipeline(
        [
            ("pca", PCA(n_components=64, random_state=42)),
            ("svc", SVC(kernel="rbf", C=5.0, gamma="scale", probability=True, random_state=42)),
        ]
    )
    svm_model.fit(X_train_flat, y_train)
    svm_time = time.perf_counter() - t0
    svm_metrics = compute_classification_metrics(y_test, svm_model.predict(X_test_flat))
    svm_metrics.update({"model_name": "Support Vector Machine (SVM)", "model_file": "svm.joblib", "training_time_sec": round(svm_time, 2)})
    results["svm"] = svm_metrics
    joblib.dump(svm_model, os.path.join(model_dir, "svm.joblib"), compress=3)

    t0 = time.perf_counter()
    rf_model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    rf_model.fit(X_train_flat, y_train)
    rf_time = time.perf_counter() - t0
    rf_metrics = compute_classification_metrics(y_test, rf_model.predict(X_test_flat))
    rf_metrics.update({"model_name": "Random Forest Classifier", "model_file": "random_forest.joblib", "training_time_sec": round(rf_time, 2)})
    results["random_forest"] = rf_metrics
    joblib.dump(rf_model, os.path.join(model_dir, "random_forest.joblib"), compress=3)

    X_tr_cnn, X_val_cnn, y_tr_cnn, y_val_cnn = train_test_split(
        X_train_cnn, y_train, test_size=0.1, stratify=y_train, random_state=42
    )
    cnn_model = build_cnn_model()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
    ]
    t0 = time.perf_counter()
    history = cnn_model.fit(
        X_tr_cnn,
        y_tr_cnn,
        validation_data=(X_val_cnn, y_val_cnn),
        epochs=cnn_epochs,
        batch_size=128,
        callbacks=callbacks,
        verbose=2,
    )
    cnn_time = time.perf_counter() - t0
    cnn_pred = np.argmax(cnn_model.predict(X_test_cnn, batch_size=256, verbose=0), axis=1)
    cnn_metrics = compute_classification_metrics(y_test, cnn_pred)
    cnn_metrics.update({"model_name": "Convolutional Neural Network (CNN)", "model_file": "cnn_model.keras", "training_time_sec": round(cnn_time, 2)})
    results["cnn"] = cnn_metrics
    cnn_model.save(os.path.join(model_dir, "cnn_model.keras"))

    history_dict = {k: [float(val) for val in vals] for k, vals in history.history.items()}
    with open(os.path.join(model_dir, "cnn_history.json"), "w", encoding="utf-8") as fp:
        json.dump(history_dict, fp, indent=2)

    return save_evaluation_artifacts(
        results=results,
        summary=summary,
        X_train_flat=X_train_flat,
        y_train=y_train,
        y_test=y_test,
        model_dir=model_dir,
        viz_dir=viz_dir,
        cnn_history=history_dict,
    )


def main() -> None:
    """Run training pipeline and print summary metrics to stdout."""
    print("Starting Handwritten Digit Recognition ML Pipeline...")
    payload = train_all_models()
    ds = payload["dataset_summary"]

    print("\n--- Data Cleaning Summary ---")
    print(f"Train samples: {ds['train_samples']:,} (missing: {ds['missing_values_train']}, duplicates: {ds['duplicate_rows_train']})")
    print(f"Test samples:  {ds['test_samples']:,} (missing: {ds['missing_values_test']})")
    print(f"Pixel range:   [{ds['pixel_min']:.1f}, {ds['pixel_max']:.1f}]")

    print("\n--- Model Comparison (Test Set: 10,000 Images) ---")
    for _, info in payload["models"].items():
        print(
            f"  {info['model_name']:34s} | "
            f"Acc: {info['accuracy']*100:6.2f}% | "
            f"Prec: {info['precision_weighted']*100:6.2f}% | "
            f"Rec: {info['recall_weighted']*100:6.2f}% | "
            f"F1: {info['f1_weighted']*100:6.2f}% | "
            f"Time: {info['training_time_sec']:6.2f}s"
        )

    print(f"\nBest Performing Model: {payload['best_model_name']}")
    print(f"Saved Best Model File: model/{payload['best_model_file']}")


if __name__ == "__main__":
    main()
