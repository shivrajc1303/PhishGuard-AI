
import re
import pandas as pd
import numpy as np
import tldextract

from urllib.parse import urlsplit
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

print("Loading dataset...")
df = pd.read_csv("phishguard_cleaned.csv")
df["url"] = df["url"].astype(str).str.strip()
df["label"] = df["label"].str.strip().str.lower()
df = df[df["label"].isin(["legitimate", "phishing"])]
df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)

y = df["label"].map({"legitimate": 0, "phishing": 1}).to_numpy()

# Group by registrable domain to avoid domain overlap.
extractor = tldextract.TLDExtract(suffix_list_urls=())

def get_domain(url):
    result = extractor(url)
    if result.domain and result.suffix:
        return f"{result.domain}.{result.suffix}".lower()
    return (result.domain or result.subdomain or url).lower()

groups = df["url"].map(get_domain).to_numpy()

splitter = GroupShuffleSplit(
    n_splits=1, test_size=0.20, random_state=42
)
train_idx, test_idx = next(
    splitter.split(df["url"], y, groups=groups)
)

def normalize_url(url):
    url = str(url).strip().lower()
    url = re.sub(r"^https?://", "", url)
    url = re.sub(r"^www\.", "", url)
    return url

X_train = df["url"].iloc[train_idx].map(normalize_url)
X_test = df["url"].iloc[test_idx].map(normalize_url)
y_train = y[train_idx]
y_test = y[test_idx]

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Domain overlap:", len(set(groups[train_idx]) & set(groups[test_idx])))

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
            random_state=42,
        ),
    ),
])

print("\nTraining normalized baseline...")
model.fit(X_train, y_train)

pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]

print("\n--- NORMALIZED MODEL RESULTS ---")
print(f"Accuracy:          {accuracy_score(y_test, pred):.4f}")
print(f"Balanced accuracy: {balanced_accuracy_score(y_test, pred):.4f}")
print(f"ROC-AUC:           {roc_auc_score(y_test, prob):.4f}")
print("\nConfusion matrix:")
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

print("\nExperiment complete. Existing models were not modified.")
