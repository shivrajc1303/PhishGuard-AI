
import pandas as pd
import numpy as np
import tldextract

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

DATA_PATH = "phishguard_cleaned.csv"
RANDOM_STATE = 42

print("Loading cleaned dataset...")
df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["url", "label"]).copy()
df["url"] = df["url"].astype(str).str.strip()
df["label"] = df["label"].str.lower().str.strip()

# Keep only the two expected classes.
df = df[df["label"].isin(["legitimate", "phishing"])].copy()
df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)

# Convert labels: legitimate = 0, phishing = 1.
y = df["label"].map({"legitimate": 0, "phishing": 1}).to_numpy()

# Extract registrable domains using the Public Suffix List.
extractor = tldextract.TLDExtract(suffix_list_urls=())
def get_domain(url):
    result = extractor(url)
    if result.domain and result.suffix:
        return f"{result.domain}.{result.suffix}".lower()
    return (result.domain or result.subdomain or url).lower()

groups = df["url"].map(get_domain).to_numpy()

print(f"Rows: {len(df):,}")
print("Label counts:")
print(df["label"].value_counts().to_string())

# Keep every registrable domain entirely within one split.
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE,
)
train_idx, test_idx = next(
    splitter.split(df["url"], y, groups=groups)
)

X_train = df["url"].iloc[train_idx]
X_test = df["url"].iloc[test_idx]
y_train = y[train_idx]
y_test = y[test_idx]
train_domains = set(groups[train_idx])
test_domains = set(groups[test_idx])

print(f"\nTraining URLs: {len(train_idx):,}")
print(f"Testing URLs:  {len(test_idx):,}")
print(f"Training domains: {len(train_domains):,}")
print(f"Testing domains:  {len(test_domains):,}")
print(f"Domain overlap: {len(train_domains & test_domains)}")

print("\nTraining label counts:")
print(pd.Series(y_train).value_counts().sort_index().rename(
    index={0: "legitimate", 1: "phishing"}
).to_string())

print("\nTesting label counts:")
print(pd.Series(y_test).value_counts().sort_index().rename(
    index={0: "legitimate", 1: "phishing"}
).to_string())

# Character-level TF-IDF is a useful URL-classification baseline.
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=2,
            max_features=500_000,
            sublinear_tf=True,
            dtype=np.float32,
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    ),
])

print("\nTraining baseline model...")
model.fit(X_train, y_train)

print("Predicting test URLs...")
pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]

print("\n--- DOMAIN-AWARE BASELINE RESULTS ---")
print(f"Accuracy:          {accuracy_score(y_test, pred):.4f}")
print(f"Balanced accuracy: {balanced_accuracy_score(y_test, pred):.4f}")
print(f"ROC-AUC:           {roc_auc_score(y_test, prob):.4f}")

print("\nConfusion matrix (rows=true, columns=predicted):")
print(confusion_matrix(y_test, pred, labels=[0, 1]))

print("\nClassification report:")
print(classification_report(
    y_test,
    pred,
    labels=[0, 1],
    target_names=["legitimate", "phishing"],
    digits=4,
    zero_division=0,
))

print("\nDomain-aware baseline evaluation complete.")
print("Note: domain separation reduces leakage, but dataset label quality")
print("and temporal generalization still require independent validation.")


import joblib

print("\n--- THRESHOLD COMPARISON ---")
for threshold in [0.30, 0.40, 0.50, 0.60]:
    threshold_pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_test, threshold_pred, labels=[0, 1]
    ).ravel()

    phishing_recall = tp / (tp + fn) if (tp + fn) else 0
    legitimate_recall = tn / (tn + fp) if (tn + fp) else 0

    print(
        f"Threshold={threshold:.2f} | "
        f"Phishing recall={phishing_recall:.4f} | "
        f"Legitimate recall={legitimate_recall:.4f} | "
        f"Missed phishing={fn} | False alarms={fp}"
    )

joblib.dump(model, "baseline_url_model.joblib")
print("\nSaved baseline model: baseline_url_model.joblib")
