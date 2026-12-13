
import pandas as pd  # type: ignore[reportMissingModuleSource]
from urllib.parse import urlparse

from sklearn.model_selection import GroupShuffleSplit  # type: ignore[reportMissingModuleSource]
from sklearn.pipeline import Pipeline  # type: ignore[reportMissingModuleSource]
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[reportMissingModuleSource]
from sklearn.linear_model import LogisticRegression  # type: ignore[reportMissingModuleSource]
from sklearn.metrics import (  # type: ignore[reportMissingModuleSource]
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

DATASET_PATH = "phishing_features.csv"
RANDOM_STATE = 42


def extract_domain(url):
    url = str(url).strip()
    parsed = urlparse(url if "://" in url else "//" + url)
    return (parsed.hostname or "").lower().rstrip(".")


print("Loading dataset...")
df = pd.read_csv(DATASET_PATH)
df = df[["url", "label"]].dropna().copy()
df["url"] = df["url"].astype(str).str.strip()
df["label"] = df["label"].astype(int)
df["domain"] = df["url"].apply(extract_domain)

df = df[
    (df["url"] != "")
    & (df["domain"] != "")
    & (df["label"].isin([0, 1]))
].reset_index(drop=True)

# Split by domain groups so each domain belongs to only one split.
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE,
)

train_idx, test_idx = next(
    splitter.split(df["url"], df["label"], groups=df["domain"])
)

train = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()

print(f"\nTotal URLs: {len(df)}")
print(f"Training URLs: {len(train)}")
print(f"Testing URLs: {len(test)}")
print(f"Training domains: {train['domain'].nunique()}")
print(f"Testing domains: {test['domain'].nunique()}")

overlap = set(train["domain"]) & set(test["domain"])
print(f"Domain overlap: {len(overlap)}")

print("\nTraining label counts:")
print(train["label"].value_counts().sort_index().to_string())
print("\nTesting label counts:")
print(test["label"].value_counts().sort_index().to_string())

if train["label"].nunique() < 2 or test["label"].nunique() < 2:
    raise ValueError(
        "The domain split does not contain both classes in train and test. "
        "We need a different group-splitting strategy."
    )

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=2,
            max_features=200000,
            sublinear_tf=True,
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

print("\nTraining on training domains...")
model.fit(train["url"], train["label"])

pred = model.predict(test["url"])
prob = model.predict_proba(test["url"])[:, 1]

print("\n--- Unseen-Domain Evaluation ---")
print(f"Accuracy: {accuracy_score(test['label'], pred):.4f}")
print(f"Balanced accuracy: {balanced_accuracy_score(test['label'], pred):.4f}")
print(f"ROC-AUC: {roc_auc_score(test['label'], prob):.4f}")

print("\nClassification report:")
print(classification_report(
    test["label"],
    pred,
    labels=[0, 1],
    target_names=["Legitimate", "Phishing"],
    zero_division=0,
))

print("Confusion matrix (rows=true, columns=predicted):")
print(confusion_matrix(test["label"], pred, labels=[0, 1]))

print("\nUnseen-domain experiment complete.")
print("Interpret results cautiously: dataset labels and class balance may be biased.")
