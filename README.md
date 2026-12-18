# Handwritten Digit Recognition System

An end-to-end Machine Learning and Deep Learning web application that recognizes handwritten digits (`0–9`) from the official **MNIST Handwritten Digit Dataset** (70,000 grayscale images: 60,000 training and 10,000 testing).

---

## Project Highlights

- **Real MNIST Dataset Pipeline:** Loads the MNIST training (`60,000` images) and testing (`10,000` images) CSV files directly from the project root (`Handwritten Digit Recognition System_train.csv` / `_test.csv` or `mnist_train.csv` / `mnist_test.csv`), validates zero missing/duplicate records, and normalizes pixel values from `[0, 255]` to `[0.0, 1.0]`.
- **MNIST-Consistent Image Preprocessing:** Converts uploaded images (`PNG`, `JPG`, `JPEG`) and interactive canvas drawings into centered, aspect-ratio-preserved `28×28` grayscale images with automatic light/dark background polarity detection.
- **Multi-Model Benchmarking:** Trains and compares **Logistic Regression**, **Support Vector Machine (SVM)**, **Random Forest Classifier**, and a **Convolutional Neural Network (CNN)** using **Accuracy**, **Precision**, **Recall**, **F1 Score**, and **Confusion Matrices**.
- **Model Persistence:** Automatically selects the best-performing model (**CNN — 99.14% test accuracy**) and saves all trained models in `model/` (`cnn_model.keras` and `.joblib` files).
- **Interactive Streamlit Dashboard:** Features a live drawing canvas, image uploader, MNIST test sample tester, styled model comparison table, confusion matrix explorer, and interactive EDA visualizations.

---

## Project Files

```text
Handwritten Digit Recognition System/
├── app.py                                           # Interactive Streamlit web dashboard
├── run_training.py                                  # End-to-end preprocessing, training & evaluation CLI
├── requirements.txt                                 # Required Python libraries
├── README.md                                        # Project documentation
├── Handwritten Digit Recognition System_train.csv   # MNIST training dataset (60,000 images, ~109.6 MB)
├── Handwritten Digit Recognition System_test.csv    # MNIST testing dataset (10,000 images, ~18.3 MB)
├── Handwritten_Digit_Recognition_Project_Report.pdf # 5-page ML project report with UI screenshots
├── model/                                           # Saved trained models & evaluation JSON/CSV
└── visualizations/                                  # Generated EDA & confusion matrix PNG plots
```

---

## Model Evaluation Summary (MNIST Test Set: 10,000 Images)

| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1 Score (Weighted) | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Convolutional Neural Network (CNN)** 🏆 | **99.14%** | **99.14%** | **99.14%** | **99.14%** | 1280.06s |
| **Support Vector Machine (SVM)** | 98.58% | 98.58% | 98.58% | 98.58% | 165.54s |
| **Random Forest Classifier** | 97.07% | 97.07% | 97.07% | 97.07% | 93.93s |
| **Logistic Regression** | 92.18% | 92.17% | 92.18% | 92.16% | 34.16s |

**Selected Best Model:** `Convolutional Neural Network (CNN)` (`model/cnn_model.keras`)

---

## Dataset Download Instructions (`mnist_train.csv` & `mnist_test.csv`)

This project uses the **MNIST in CSV** dataset (`60,000` training images + `10,000` testing images):

> **Important GitHub Note on `mnist_train.csv`:**  
> `mnist_train.csv` (also saved locally as `Handwritten Digit Recognition System_train.csv`) is **109,640,201 bytes (~109.6 MB)**, which exceeds GitHub's **100 MB** single-file upload limit. Therefore, if you are setting up this repository from GitHub, download `mnist_train.csv` (and `mnist_test.csv` if needed) using the steps below.

1. Download the dataset from Kaggle: [MNIST in CSV](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)
2. Extract the archive and place `mnist_train.csv` and `mnist_test.csv` (or `Handwritten Digit Recognition System_train.csv` and `Handwritten Digit Recognition System_test.csv`) in the project root directory.
3. `run_training.py` and `app.py` automatically detect both naming conventions (`mnist_train.csv` / `mnist_test.csv` or `*_train.csv` / `*_test.csv`).

---

## How to Run Locally

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Data Cleaning, Training & Visualization Generation (Optional if `model/` is already populated)

```bash
python run_training.py
```

### 4. Launch the Interactive Streamlit Web App

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`) in your browser.
