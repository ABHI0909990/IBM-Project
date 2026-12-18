"""
Interactive Streamlit Dashboard for the Handwritten Digit Recognition System.
"""

from __future__ import annotations

import json
import os
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from PIL import Image

from run_training import (
    evaluate_saved_models,
    preprocess_digit_image,
    resolve_mnist_csv_paths,
)

# ---------------------------------------------------------------------------
# Compatibility shim for streamlit-drawable-canvas across Streamlit versions
# ---------------------------------------------------------------------------
def _patch_drawable_canvas_if_needed() -> None:
    """Ensure streamlit-drawable-canvas works cleanly across Streamlit versions."""
    try:
        import streamlit.elements.image as st_image

        if not hasattr(st_image, "image_to_url"):
            from streamlit.elements.lib import image_utils
            from streamlit.elements.lib.layout_utils import LayoutConfig

            def _compat_image_to_url(
                image: Any,
                width: int,
                clamp: bool,
                channels: str,
                output_format: str,
                image_id: str,
            ) -> str:
                layout_config = LayoutConfig(
                    width=width if isinstance(width, int) and width > 0 else "content"
                )
                return image_utils.image_to_url(
                    image,
                    layout_config,
                    clamp,
                    channels,
                    output_format,
                    image_id,
                )

            st_image.image_to_url = _compat_image_to_url  # type: ignore[attr-defined]
    except Exception:
        pass


_patch_drawable_canvas_if_needed()
from streamlit_drawable_canvas import st_canvas  # noqa: E402


MODEL_DIR = "model"
VIZ_DIR = "visualizations"
DATASET_DIR = "."
METRICS_PATH = os.path.join(MODEL_DIR, "metrics_summary.json")


st.set_page_config(
    page_title="Handwritten Digit Recognition System",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply clean, modern styling aligned with the reference dashboard."""
    st.markdown(
        """
        <style>
        .hero-banner {
            background: linear-gradient(135deg, #0f172a 0%, #0f766e 100%);
            padding: 1.55rem 2rem;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 1.35rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
        }
        .hero-banner h1 {
            margin: 0;
            font-size: 2rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hero-banner p {
            margin: 0.45rem 0 0 0;
            font-size: 1rem;
            color: #cbd5e1;
        }
        .metric-card {
            background-color: rgba(15, 118, 110, 0.06);
            border: 1px solid rgba(148, 163, 184, 0.35);
            border-radius: 12px;
            padding: 1rem 1.2rem;
            text-align: center;
        }
        .metric-card-value {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0f766e;
            margin: 0.15rem 0;
        }
        .metric-card-label {
            font-size: 0.82rem;
            font-weight: 600;
            opacity: 0.82;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .prediction-card {
            background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
            border: 1.5px solid #10b981;
            border-radius: 14px;
            padding: 1.35rem;
            text-align: center;
            color: #064e3b;
            margin-bottom: 1rem;
        }
        .prediction-digit {
            font-size: 4rem;
            font-weight: 800;
            color: #065f46;
            line-height: 1.05;
            margin: 0.2rem 0;
        }
        .prediction-conf {
            font-size: 1.05rem;
            font-weight: 700;
            color: #047857;
        }
        .step-card {
            border: 1px solid rgba(148, 163, 184, 0.35);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            height: 100%;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_metrics_summary() -> dict[str, Any] | None:
    """Load saved evaluation metrics and dataset statistics."""
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH, encoding="utf-8") as fp:
        return json.load(fp)


@st.cache_data
def load_mnist_test_sample_df() -> pd.DataFrame | None:
    """Load the 10,000-row MNIST test CSV for interactive EDA & sample testing."""
    try:
        _, test_path = resolve_mnist_csv_paths(DATASET_DIR)
        return pd.read_csv(test_path)
    except FileNotFoundError:
        return None


@st.cache_resource
def load_trained_model(model_key: str, model_file: str) -> Any:
    """Load and cache a trained scikit-learn or TensorFlow/Keras model."""
    full_path = os.path.join(MODEL_DIR, model_file)
    if not os.path.exists(full_path):
        raise FileNotFoundError(f"Saved model file not found: {full_path}")

    if model_key == "cnn" or model_file.endswith(".keras") or model_file.endswith(".h5"):
        import tensorflow as tf

        return tf.keras.models.load_model(full_path)
    return joblib.load(full_path)


def predict_digit_probabilities(
    model: Any,
    model_key: str,
    processed: dict[str, Any],
) -> tuple[int, np.ndarray]:
    """Run inference with the selected model and return (predicted_digit, 10-class probs)."""
    if model_key == "cnn":
        probs = model.predict(processed["cnn_input"], verbose=0)[0]
    else:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(processed["flat_input"])[0]
        else:
            pred = int(model.predict(processed["flat_input"])[0])
            probs = np.zeros(10, dtype=np.float32)
            probs[pred] = 1.0

    probs = np.asarray(probs, dtype=np.float64)
    probs = np.clip(probs, 0.0, 1.0)
    if probs.sum() > 0:
        probs = probs / probs.sum()
    return int(np.argmax(probs)), probs


def render_probability_chart(probs: np.ndarray, predicted_digit: int) -> plt.Figure:
    """Create a probability distribution bar chart across digits 0-9."""
    digits = list(range(10))
    percentages = probs * 100.0
    colors = ["#10b981" if d == predicted_digit else "#94a3b8" for d in digits]

    fig, ax = plt.subplots(figsize=(7.5, 3.5), constrained_layout=True)
    bars = ax.bar(digits, percentages, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax.set_xticks(digits)
    ax.set_ylim(0, 112)
    ax.set_xlabel("Digit Class (0–9)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Probability (%)", fontsize=10, fontweight="bold")
    ax.set_title("Class Probability Distribution", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    for bar, pct in zip(bars, percentages):
        if pct >= 0.5:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.8,
                f"{pct:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if pct == percentages.max() else "normal",
            )
    return fig


def init_session_state() -> None:
    """Initialize session keys used for resetting canvas, uploads, and sample digits."""
    if "canvas_key" not in st.session_state:
        st.session_state.canvas_key = 0
    if "upload_key" not in st.session_state:
        st.session_state.upload_key = 0
    if "sample_idx" not in st.session_state:
        st.session_state.sample_idx = 0


def build_comparison_dataframe(summary_data: dict[str, Any]) -> pd.DataFrame:
    """Build a sorted DataFrame comparing all trained models."""
    best_key = summary_data["best_model_key"]
    rows = []
    for k, m in summary_data["models"].items():
        rows.append(
            {
                "Model": m["model_name"] + (" 🏆" if k == best_key else ""),
                "Accuracy (%)": round(m["accuracy"] * 100, 2),
                "Precision (%)": round(m["precision_weighted"] * 100, 2),
                "Recall (%)": round(m["recall_weighted"] * 100, 2),
                "F1 Score (%)": round(m["f1_weighted"] * 100, 2),
                "Macro F1 (%)": round(m["f1_macro"] * 100, 2),
                "Train Time (s)": round(float(m.get("training_time_sec", 0.0)), 2),
            }
        )
    return pd.DataFrame(rows).sort_values("Accuracy (%)", ascending=False).reset_index(drop=True)


def render_styled_comparison_table(df: pd.DataFrame) -> None:
    """Render comparison DataFrame with best scores highlighted."""
    styled = (
        df.style.highlight_max(
            subset=["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 Score (%)", "Macro F1 (%)"],
            props="background-color: #d1fae5; color: #064e3b; font-weight: 700;",
        )
        .highlight_min(
            subset=["Train Time (s)"],
            props="background-color: #dbeafe; color: #1e3a8a; font-weight: 700;",
        )
        .format(
            {
                "Accuracy (%)": "{:.2f}%",
                "Precision (%)": "{:.2f}%",
                "Recall (%)": "{:.2f}%",
                "F1 Score (%)": "{:.2f}%",
                "Macro F1 (%)": "{:.2f}%",
                "Train Time (s)": "{:.2f}s",
            }
        )
    )
    st.dataframe(styled, width="stretch", hide_index=True)


def render_sidebar(summary_data: dict[str, Any]) -> None:
    """Render sidebar with project summary, best model KPIs, and evaluation refresh."""
    ds = summary_data["dataset_summary"]
    best_key = summary_data["best_model_key"]
    best_info = summary_data["models"][best_key]

    try:
        train_csv_path, test_csv_path = resolve_mnist_csv_paths(DATASET_DIR)
        train_csv_name = os.path.basename(train_csv_path)
        test_csv_name = os.path.basename(test_csv_path)
    except FileNotFoundError:
        train_csv_name = "mnist_train.csv"
        test_csv_name = "mnist_test.csv"

    st.sidebar.header("Project Overview")
    st.sidebar.markdown(
        f"""
        - **Dataset Images:** {ds['train_samples'] + ds['test_samples']:,}
        - **Train Split:** {ds['train_samples']:,} (`{train_csv_name}`)
        - **Test Split:** {ds['test_samples']:,} (`{test_csv_name}`)
        - **Best Model:** `{best_info['model_name']}`
        """
    )
    st.sidebar.metric("Test Accuracy", f"{best_info['accuracy'] * 100:.2f}%")
    st.sidebar.metric("Weighted F1 Score", f"{best_info['f1_weighted'] * 100:.2f}%")
    st.sidebar.metric("Weighted Precision", f"{best_info['precision_weighted'] * 100:.2f}%")

    st.sidebar.divider()
    if st.sidebar.button("🔄 Re-evaluate Saved Models", width="stretch"):
        with st.spinner("Re-evaluating saved models and regenerating charts..."):
            evaluate_saved_models(DATASET_DIR, MODEL_DIR, VIZ_DIR)
        st.cache_data.clear()
        st.sidebar.success("Metrics and charts refreshed!")
        st.rerun()


def render_home_tab(summary_data: dict[str, Any]) -> None:
    """Render project introduction, dataset KPIs, pipeline overview, and comparison summary."""
    ds = summary_data["dataset_summary"]
    best_key = summary_data["best_model_key"]
    best_info = summary_data["models"][best_key]

    col1, col2, col3, col4 = st.columns(4)
    cards = [
        (col1, "Total MNIST Images", f"{ds['train_samples'] + ds['test_samples']:,}"),
        (col2, "Train / Test Split", f"{ds['train_samples']:,} / {ds['test_samples']:,}"),
        (col3, "Best Model", best_info["model_name"].split(" (")[0]),
        (col4, "Best Test Accuracy", f"{best_info['accuracy'] * 100:.2f}%"),
    ]
    for col, label, val in cards:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-card-label">{label}</div>
                    <div class="metric-card-value">{val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("Project Pipeline & Methodology")
    p1, p2, p3, p4 = st.columns(4)
    steps = [
        (
            p1,
            "1. Dataset & Cleaning",
            "Loads the actual 60,000 training and 10,000 testing MNIST CSV samples, verifies missing/duplicate rows, and normalizes pixel values to [0.0, 1.0].",
        ),
        (
            p2,
            "2. Multi-Model Training",
            "Trains Logistic Regression, Support Vector Machine (SVM), Random Forest Classifier, and a Convolutional Neural Network (CNN).",
        ),
        (
            p3,
            "3. Evaluation & Selection",
            "Benchmarks all models using Accuracy, Precision, Recall, F1 Score, and Confusion Matrices, saving the top model for fast inference.",
        ),
        (
            p4,
            "4. Live Recognition",
            "Converts uploaded images or canvas drawings into centered 28×28 grayscale MNIST tensors and displays predicted digit & class probabilities.",
        ),
    ]
    for col, title, desc in steps:
        with col:
            st.markdown(
                f"""
                <div class="step-card">
                    <h4>{title}</h4>
                    <p style="font-size:0.92rem; opacity:0.88;">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("Technology Stack")
    st.info(
        "**Python** • **NumPy & Pandas** • **Scikit-learn** (Logistic Regression, SVM, Random Forest) • "
        "**TensorFlow / Keras** (CNN) • **Matplotlib & Seaborn** • **Pillow (PIL)** • **Joblib** • **Streamlit**"
    )

    st.subheader("Trained Model Summary")
    render_styled_comparison_table(build_comparison_dataframe(summary_data))


def render_recognition_tab(summary_data: dict[str, Any]) -> None:
    """Render the Drawing Canvas, Image Upload, and MNIST Sample Test Studio."""
    st.subheader("Interactive Digit Recognition Studio")
    st.caption(
        "Draw a digit (0–9), upload a handwritten image (PNG, JPG, JPEG), or test a real MNIST sample."
    )

    models_meta = summary_data["models"]
    best_key = summary_data["best_model_key"]
    ordered_keys = [best_key] + [k for k in models_meta if k != best_key]

    ctrl_col1, ctrl_col2 = st.columns([2.4, 1])
    with ctrl_col1:
        selected_key = st.selectbox(
            "Prediction Model",
            options=ordered_keys,
            format_func=lambda k: (
                f"{models_meta[k]['model_name']} — {models_meta[k]['accuracy']*100:.2f}% acc"
                + (" (Best Model)" if k == best_key else "")
            ),
        )
    with ctrl_col2:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        if st.button("🔄 Reset / Clear All", width="stretch", type="secondary"):
            st.session_state.canvas_key += 1
            st.session_state.upload_key += 1
            st.session_state.sample_idx = 0
            st.rerun()

    model_info = models_meta[selected_key]
    model = load_trained_model(selected_key, model_info["model_file"])

    sub_draw, sub_upload, sub_sample = st.tabs(
        ["✏️ Draw Digit", "📤 Upload Image", "🎲 Test MNIST Sample"]
    )

    with sub_draw:
        left_col, right_col = st.columns([1, 1.3], gap="large")
        with left_col:
            stroke_width = st.slider(
                "Brush Stroke Width", min_value=10, max_value=32, value=20, step=2
            )
            canvas_result = st_canvas(
                fill_color="rgba(255, 255, 255, 1)",
                stroke_width=stroke_width,
                stroke_color="#FFFFFF",
                background_color="#000000",
                height=300,
                width=300,
                drawing_mode="freedraw",
                return_image_data=True,
                key=f"digit_canvas_{st.session_state.canvas_key}",
            )
            c1, c2 = st.columns(2)
            with c1:
                predict_draw = st.button("🚀 Predict Digit", type="primary", width="stretch")
            with c2:
                if st.button("🧹 Clear Canvas", width="stretch"):
                    st.session_state.canvas_key += 1
                    st.rerun()

        with right_col:
            if canvas_result.image_data is not None:
                processed = preprocess_digit_image(canvas_result.image_data, is_canvas=True)
                if processed["is_empty"]:
                    st.info("Draw any digit (0–9) on the canvas to run prediction.")
                elif predict_draw or not processed["is_empty"]:
                    _display_prediction_output(
                        original_preview=Image.fromarray(canvas_result.image_data.astype(np.uint8)),
                        original_caption="Canvas Drawing",
                        processed=processed,
                        model=model,
                        model_key=selected_key,
                        model_name=model_info["model_name"],
                    )
            else:
                st.info("Draw any digit (0–9) on the canvas to run prediction.")

    with sub_upload:
        up_left, up_right = st.columns([1, 1.3], gap="large")
        with up_left:
            uploaded_file = st.file_uploader(
                "Upload handwritten digit image (PNG, JPG, JPEG)",
                type=["png", "jpg", "jpeg"],
                key=f"digit_uploader_{st.session_state.upload_key}",
            )
            if uploaded_file is not None:
                pil_image = Image.open(uploaded_file)
                st.image(pil_image, caption="Uploaded Image", width=260)
                if st.button("🧹 Clear Uploaded Image", width="stretch"):
                    st.session_state.upload_key += 1
                    st.rerun()

        with up_right:
            if uploaded_file is None:
                st.info(
                    "Upload a PNG, JPG, or JPEG handwritten digit. Light and dark backgrounds are normalized automatically."
                )
            else:
                pil_image = Image.open(uploaded_file)
                processed = preprocess_digit_image(pil_image, is_canvas=False)
                if processed["is_empty"]:
                    st.warning("No clear digit foreground detected. Please try another image.")
                else:
                    _display_prediction_output(
                        original_preview=pil_image,
                        original_caption="Uploaded Image",
                        processed=processed,
                        model=model,
                        model_key=selected_key,
                        model_name=model_info["model_name"],
                    )

    with sub_sample:
        test_df = load_mnist_test_sample_df()
        if test_df is None:
            st.warning("MNIST test CSV (`mnist_test.csv` or `Handwritten Digit Recognition System_test.csv`) not found.")
        else:
            s_left, s_right = st.columns([1, 1.3], gap="large")
            with s_left:
                if st.button("🎲 Random MNIST Test Digit", type="primary", width="stretch"):
                    st.session_state.sample_idx = int(np.random.randint(0, len(test_df)))

                chosen_idx = st.number_input(
                    "Test Sample Index (0–9999)",
                    min_value=0,
                    max_value=len(test_df) - 1,
                    value=int(st.session_state.sample_idx),
                    step=1,
                )
                st.session_state.sample_idx = int(chosen_idx)
                row = test_df.iloc[int(chosen_idx)]
                true_label = int(row["label"])
                raw_pixels = row.drop(labels=["label"]).to_numpy(dtype=np.uint8).reshape(28, 28)
                sample_pil = Image.fromarray(raw_pixels, mode="L").resize((220, 220), Image.Resampling.NEAREST)
                st.image(sample_pil, caption=f"Actual Label: {true_label}")

            with s_right:
                norm_arr = raw_pixels.astype(np.float32) / 255.0
                processed = {
                    "is_empty": False,
                    "display_28x28": raw_pixels,
                    "flat_input": norm_arr.reshape(1, 784),
                    "cnn_input": norm_arr.reshape(1, 28, 28, 1),
                    "inverted": False,
                }
                _display_prediction_output(
                    original_preview=sample_pil,
                    original_caption=f"MNIST Test #{int(chosen_idx)} (True: {true_label})",
                    processed=processed,
                    model=model,
                    model_key=selected_key,
                    model_name=model_info["model_name"],
                )


def _display_prediction_output(
    original_preview: Image.Image,
    original_caption: str,
    processed: dict[str, Any],
    model: Any,
    model_key: str,
    model_name: str,
) -> None:
    """Render prediction card, original vs 28x28 image comparison, and class probabilities."""
    predicted_digit, probs = predict_digit_probabilities(model, model_key, processed)
    confidence = float(probs[predicted_digit] * 100.0)

    res_col1, res_col2, res_col3 = st.columns([1.15, 0.9, 0.9], gap="medium")
    with res_col1:
        st.markdown(
            f"""
            <div class="prediction-card">
                <div style="font-size:0.85rem; font-weight:700; text-transform:uppercase; color:#065f46;">
                    Predicted Digit
                </div>
                <div class="prediction-digit">{predicted_digit}</div>
                <div class="prediction-conf">Confidence: {confidence:.2f}%</div>
                <div style="font-size:0.78rem; color:#047857; margin-top:0.35rem;">
                    Model: {model_name}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with res_col2:
        st.image(original_preview, caption=original_caption, width="stretch")
    with res_col3:
        st.image(
            processed["display_28x28"],
            caption="Processed 28×28 Grayscale",
            width="stretch",
            clamp=True,
        )
        if processed.get("inverted"):
            st.caption("Auto-inverted light background to match MNIST.")

    fig = render_probability_chart(probs, predicted_digit)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    prob_df = pd.DataFrame(
        {
            "Digit": list(range(10)),
            "Probability (%)": [round(float(p * 100.0), 2) for p in probs],
        }
    )
    with st.expander("View Exact Class Probabilities (0–9)"):
        st.dataframe(prob_df, width="stretch", hide_index=True)


def render_model_performance_tab(summary_data: dict[str, Any]) -> None:
    """Display model evaluation metrics, comparison chart, confusion matrix, and CNN curves."""
    st.subheader("Classification Model Comparison")

    models_meta = summary_data["models"]
    best_key = summary_data["best_model_key"]
    best_info = models_meta[best_key]

    st.success(
        f"Selected Best Model: **{best_info['model_name']}** "
        f"(Accuracy: **{best_info['accuracy']*100:.2f}%**, F1: **{best_info['f1_weighted']*100:.2f}%** | "
        f"saved to `model/{best_info['model_file']}`)"
    )

    render_styled_comparison_table(build_comparison_dataframe(summary_data))

    comp_img = os.path.join(VIZ_DIR, "model_comparison.png")
    if os.path.exists(comp_img):
        st.image(
            comp_img,
            caption="Model Performance Comparison (Accuracy, Precision, Recall, F1 Score)",
            width="stretch",
        )

    ordered_keys = [best_key] + [k for k in models_meta if k != best_key]
    inspect_key = st.selectbox(
        "Inspect Confusion Matrix & Per-Class Classification Report",
        options=ordered_keys,
        format_func=lambda k: models_meta[k]["model_name"],
        key="eval_model_selector",
    )

    cm_col, rep_col = st.columns([1.25, 1], gap="large")
    with cm_col:
        cm_path = os.path.join(VIZ_DIR, f"confusion_matrix_{inspect_key}.png")
        if not os.path.exists(cm_path):
            cm_path = os.path.join(VIZ_DIR, "confusion_matrix.png")
        if os.path.exists(cm_path):
            st.image(
                cm_path,
                caption=f"Confusion Matrix — {models_meta[inspect_key]['model_name']}",
                width="stretch",
            )

    with rep_col:
        report = models_meta[inspect_key]["classification_report"]
        per_class = [
            {
                "Digit": digit,
                "Precision (%)": round(report.get(str(digit), {}).get("precision", 0.0) * 100, 2),
                "Recall (%)": round(report.get(str(digit), {}).get("recall", 0.0) * 100, 2),
                "F1 Score (%)": round(report.get(str(digit), {}).get("f1-score", 0.0) * 100, 2),
                "Support": int(report.get(str(digit), {}).get("support", 0)),
            }
            for digit in range(10)
        ]
        st.markdown(f"**Per-Class Report ({models_meta[inspect_key]['model_name']})**")
        st.dataframe(pd.DataFrame(per_class), width="stretch", hide_index=True)

    cnn_hist_img = os.path.join(VIZ_DIR, "cnn_training_history.png")
    if os.path.exists(cnn_hist_img):
        st.image(cnn_hist_img, caption="CNN Training & Validation Learning Curves", width="stretch")


def render_eda_tab(summary_data: dict[str, Any]) -> None:
    """Display MNIST dataset statistics, interactive digit filters, and visualizations."""
    st.subheader("Exploratory Data Analysis (EDA)")
    ds = summary_data["dataset_summary"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training Images", f"{ds['train_samples']:,}")
    c2.metric("Testing Images", f"{ds['test_samples']:,}")
    c3.metric("Image Resolution", "28 × 28 (784 px)")
    c4.metric("Normalized Pixel Range", f"[{ds['pixel_min']:.1f}, {ds['pixel_max']:.1f}]")

    eda_tab1, eda_tab2, eda_tab3 = st.tabs(
        ["Samples & Distribution", "Interactive Digit Explorer", "Cleaning & Split Summary"]
    )

    with eda_tab1:
        samples_img = os.path.join(VIZ_DIR, "digit_samples.png")
        if os.path.exists(samples_img):
            st.image(samples_img, caption="Sample Handwritten Digits (Classes 0–9)", width="stretch")
        dist_img = os.path.join(VIZ_DIR, "digit_distribution.png")
        if os.path.exists(dist_img):
            st.image(dist_img, caption="Training and Testing Digit Distribution (0–9)", width="stretch")

    with eda_tab2:
        test_df = load_mnist_test_sample_df()
        if test_df is None:
            st.warning("MNIST test CSV (`mnist_test.csv` or `Handwritten Digit Recognition System_test.csv`) not found.")
        else:
            selected_digits = st.multiselect(
                "Filter Digit Classes to Inspect",
                options=list(range(10)),
                default=[0, 1, 3, 7, 8],
            )
            if not selected_digits:
                selected_digits = list(range(10))

            filtered = test_df[test_df["label"].isin(selected_digits)]
            st.write(f"Showing **{len(filtered):,}** test images across classes `{selected_digits}`")

            n_sel = len(selected_digits)
            fig_mean, axes = plt.subplots(1, n_sel, figsize=(min(14, 2.3 * n_sel), 2.8), constrained_layout=True)
            if n_sel == 1:
                axes = [axes]
            for ax, digit in zip(axes, selected_digits):
                digit_pixels = (
                    test_df[test_df["label"] == digit]
                    .drop(columns=["label"])
                    .to_numpy(dtype=np.float32)
                    .mean(axis=0)
                    .reshape(28, 28)
                )
                sns.heatmap(digit_pixels, cmap="magma", cbar=False, xticklabels=False, yticklabels=False, square=True, ax=ax)
                ax.set_title(f"Avg '{digit}'", fontweight="bold")
            st.pyplot(fig_mean, width="stretch")
            plt.close(fig_mean)

            sample_rows = filtered.sample(n=min(10, len(filtered)), random_state=42)
            cols = st.columns(min(5, len(sample_rows)))
            for idx, (_, row) in enumerate(sample_rows.iterrows()):
                arr = row.drop(labels=["label"]).to_numpy(dtype=np.uint8).reshape(28, 28)
                with cols[idx % len(cols)]:
                    st.image(arr, caption=f"Label: {int(row['label'])}", width=95, clamp=True)

    with eda_tab3:
        st.json(ds)
        dist_rows = [
            {
                "Digit": d,
                "Training Count": ds["class_counts_train"].get(str(d), ds["class_counts_train"].get(d, 0)),
                "Testing Count": ds["class_counts_test"].get(str(d), ds["class_counts_test"].get(d, 0)),
            }
            for d in range(10)
        ]
        st.dataframe(pd.DataFrame(dist_rows), width="stretch", hide_index=True)


def main() -> None:
    """Launch the Streamlit Handwritten Digit Recognition dashboard."""
    inject_custom_css()
    init_session_state()

    st.markdown(
        """
        <div class="hero-banner">
            <h1>✍️ Handwritten Digit Recognition System</h1>
            <p>End-to-End Machine Learning &amp; Deep Learning Dashboard • Logistic Regression, SVM, Random Forest &amp; CNN</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    summary_data = load_metrics_summary()
    if summary_data is None:
        st.error(
            "Trained models and evaluation metrics were not found in `model/`. "
            "Please run `python run_training.py` first."
        )
        return

    render_sidebar(summary_data)

    tab_home, tab_recognize, tab_models, tab_eda = st.tabs(
        [
            "🏠 Home & Overview",
            "✍️ Recognize Digit",
            "📊 Model Performance",
            "📈 EDA & Insights",
        ]
    )

    with tab_home:
        render_home_tab(summary_data)
    with tab_recognize:
        render_recognition_tab(summary_data)
    with tab_models:
        render_model_performance_tab(summary_data)
    with tab_eda:
        render_eda_tab(summary_data)


if __name__ == "__main__":
    main()
