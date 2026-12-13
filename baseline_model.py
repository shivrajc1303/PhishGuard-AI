
import csv

from sklearn.model_selection import train_test_split  # pyright: ignore[reportMissingModuleSource]
from sklearn.pipeline import Pipeline  # pyright: ignore[reportMissingModuleSource]
from sklearn.feature_extraction.text import TfidfVectorizer  # pyright: ignore[reportMissingModuleSource]
from sklearn.linear_model import LogisticRegression  # pyright: ignore[reportMissingModuleSource]
from sklearn.metrics import (  # pyright: ignore[reportMissingModuleSource]
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
)

DATASET_PATH = "phishing_features.csv"
RANDOM_STATE = 42

print("Loading dataset...")
X = []
y = []
with open(DATASET_PATH, newline="", encoding="utf-8") as dataset_file:
    for row in csv.DictReader(dataset_file):
        url = (row.get("url") or "").strip()
        try:
            label = int(row.get("label", ""))
        except (TypeError, ValueError):
            continue
        if url and label in (0, 1):
            X.append(url)
            y.append(label)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

print(f"Total URLs: {len(X)}")
print(f"Training URLs: {len(X_train)}")
print(f"Testing URLs: {len(X_test)}")

# Character-level TF-IDF learns URL patterns without fetching URLs.
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=2,
            max_features=200000,
            sublinear_tf=True,
            dtype=float,
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
    ),
])

print("\nTraining baseline...")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n--- Baseline Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Balanced accuracy: {balanced_accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Legitimate", "Phishing"],
        zero_division=0,
    )
)

print("Confusion matrix (rows=true, columns=predicted):")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

print("\nBaseline experiment complete.")
print("This is an initial random-split result, not proof of real-world performance.")
