# PhishGuard AI 🛡️

Phishing URL Detection System combining a **Hybrid CNN-BiLSTM Deep Learning model with LIME explainability** and a **domain-aware TF-IDF + Logistic Regression baseline**, served via interactive **Streamlit** web interfaces.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18%2B-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🎯 Overview

**PhishGuard AI** (`DeepPhishGuard`) detects potentially malicious phishing URLs directly from URL strings without fetching external web pages. The repository includes two complementary modeling tracks:

1. **Deep Learning Track (`app.py`, `model.py`, `preprocess.py`, `train.py`)**
   - Character-level **CNN-BiLSTM** neural network built with TensorFlow/Keras.
   - Interactive Streamlit UI (`app.py`) with Single URL Analysis, **LIME** feature-importance explanations, Batch CSV processing, and a Model Information dashboard.
2. **Domain-Aware ML Baseline Track (`app_baseline.py`, `baseline_cleaned.py`, `domain_split_test.py`, `analyze_baseline_errors.py`)**
   - Character n-gram (`3–5`) **TF-IDF + balanced Logistic Regression** pipeline (`baseline_url_model.joblib`).
   - Uses `tldextract` and `GroupShuffleSplit` by registrable domain so no domain appears in both training and test sets, enabling realistic unseen-domain evaluation and threshold/error analysis.

---

## ✨ Features

- **Character-Level URL Modeling:** Learns suspicious character sequences, subdomain patterns, and n-grams directly from raw URLs.
- **Hybrid CNN-BiLSTM Architecture:** Multi-kernel 1D convolutions (kernel sizes `3`, `4`, `5`) combined with Bidirectional LSTM layers.
- **LIME Explainability:** Visualizes character/token contributions for individual URL predictions inside `app.py`.
- **Two Streamlit Interfaces:**
  - `app.py` — Full CNN-BiLSTM app (Single URL + LIME, Batch CSV upload/export, Metrics tab).
  - `app_baseline.py` — Lightweight TF-IDF + Logistic Regression demo app.
- **Leakage-Resistant Evaluation Scripts:** Domain-grouped train/test splitting (`GroupShuffleSplit`), URL normalization experiments, threshold comparisons (`0.30`–`0.60`), and false-positive / false-negative error export.

---

## 🏗️ Model Architecture (CNN-BiLSTM)

```text
Input URL (Character Sequence, max_length=200)
        ↓
┌───────────────────┐
│  Embedding Layer  │  ← Learned character vectors + Dropout(0.2)
└────────┬──────────┘
         ↓
┌────────────────────────────────────────┐
│       Parallel 1D CNN Branches         │
│  ┌────────┐  ┌────────┐  ┌────────┐    │
│  │Conv1D 3│  │Conv1D 4│  │Conv1D 5│    │  ← Local n-gram patterns
│  └───┬────┘  └───┬────┘  └───┬────┘    │
│      ↓           ↓           ↓         │
│  MaxPool1D   MaxPool1D   MaxPool1D     │
└──────┬───────────┬───────────┬─────────┘
       └───────────┼───────────┘
                   ↓
            Concatenate → BiLSTM → Dense → Sigmoid (0 = Legitimate, 1 = Phishing)
```

---

## 📁 Project Structure

```text
phishguard AI/
├── app.py                        # Streamlit UI (CNN-BiLSTM + LIME + Batch CSV)
├── app_baseline.py               # Streamlit UI (TF-IDF + Logistic Regression baseline)
├── preprocess.py                 # URLPreprocessor, character tokenization & padding
├── model.py                      # PhishGuardModel (Hybrid CNN-BiLSTM)
├── train.py                      # Deep learning training & evaluation pipeline
├── baseline_model.py             # Initial random-split TF-IDF baseline
├── domain_split_test.py          # Domain-grouped split test on phishing_features.csv
├── baseline_cleaned.py           # Deduplicated domain-aware TF-IDF + threshold sweep
├── baseline_normalized.py        # URL-normalized (scheme/www stripped) domain-split test
├── analyze_baseline_errors.py    # False-positive & false-negative error analysis
├── phishguard_model.keras        # Saved CNN-BiLSTM model
├── tokenizer.pkl                 # Saved character tokenizer
├── baseline_url_model.joblib     # Saved TF-IDF + Logistic Regression pipeline
├── sample_urls.csv               # Synthetic URL dataset for quick demo runs
├── evaluation_metrics.csv        # Saved metrics from train.py
├── confusion_matrix.png          # Confusion matrix plot from train.py
├── roc_curve.png                 # ROC curve plot from train.py
├── training_history.png          # Training/validation curves from train.py
├── requirements.txt              # Python dependencies
├── .gitignore                    # Ignores venvs, caches, checkpoints, large CSVs
├── LICENSE                       # MIT License
└── README.md                     # Project documentation
```

> **Note on large datasets:** Full raw/cleaned CSV datasets (`phishguard_cleaned.csv`, `balanced_urls.csv`, `phishing_features.csv`) and generated error reports (`baseline_error_analysis.csv`) are excluded via `.gitignore` to keep the repository lightweight.

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/shivrajc1303/PhishGuard-AI.git
cd PhishGuard-AI
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

---

## 📖 Usage

### Run the Streamlit Web Apps

- **CNN-BiLSTM + LIME App:**
  ```bash
  streamlit run app.py
  ```
- **TF-IDF Baseline App:**
  ```bash
  streamlit run app_baseline.py
  ```

### Train & Evaluate Models

- **Quick CNN-BiLSTM demo pipeline** (defaults to `sample_urls.csv`):
  ```bash
  python train.py
  ```
  To train on a real dataset CSV (`url,label` format with `0` = legitimate, `1` = phishing), pass `dataset_path='your_dataset.csv'` to `train_model(...)` in `train.py`.

- **Domain-aware TF-IDF experiments** (requires `phishguard_cleaned.csv` or `phishing_features.csv` locally):
  ```bash
  python baseline_cleaned.py
  python baseline_normalized.py
  python analyze_baseline_errors.py
  python domain_split_test.py
  ```

### Programmatic Inference

```python
from tensorflow import keras
from preprocess import URLPreprocessor

model = keras.models.load_model("phishguard_model.keras")
preprocessor = URLPreprocessor(max_length=200, char_level=True, max_features=100)
preprocessor.load_tokenizer("tokenizer.pkl")

url = "http://suspicious-site.tk/verify-account"
X = preprocessor.preprocess_single_url(url)
score = float(model.predict(X, verbose=0)[0][0])

print("PHISHING" if score > 0.5 else "LEGITIMATE", f"(score={score:.4f})")
```

---

## 📊 Evaluation & Data Leakage Note

- **Synthetic Demo Metrics (`sample_urls.csv`):** By default, `train.py` trains on `sample_urls.csv` (10,000 rows generated from repeated synthetic templates). Because similar/identical URLs appear in both splits, the saved `evaluation_metrics.csv` and plots below reflect `1.0000` accuracy on that synthetic demo set — **not** real-world generalization.
- **Real-World Generalization:** To avoid domain memorization and train/test leakage, `baseline_cleaned.py`, `baseline_normalized.py`, and `domain_split_test.py` deduplicate URLs and group splits by registrable domain (`GroupShuffleSplit` + `tldextract`).

| Training History (Synthetic Demo) | Confusion Matrix (Synthetic Demo) | ROC Curve (Synthetic Demo) |
| --- | --- | --- |
| ![Training History](training_history.png) | ![Confusion Matrix](confusion_matrix.png) | ![ROC Curve](roc_curve.png) |

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## 📧 Author

**Shivraj Kiran Chorage**
- GitHub: [@shivrajc1303](https://github.com/shivrajc1303)
- Email: chorageshivraj@gmail.com
