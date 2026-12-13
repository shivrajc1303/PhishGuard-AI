
import joblib
import pandas as pd
import tldextract

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import confusion_matrix

DATA_PATH = "phishguard_cleaned.csv"
MODEL_PATH = "baseline_url_model.joblib"
OUTPUT_PATH = "baseline_error_analysis.csv"

print("Loading dataset and saved baseline model...")

df = pd.read_csv(DATA_PATH)
df["url"] = df["url"].astype(str).str.strip()
df["label"] = df["label"].astype(str).str.strip().str.lower()

df = df[df["label"].isin(["legitimate", "phishing"])]
df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)

y = df["label"].map({"legitimate": 0, "phishing": 1}).to_numpy()

# Recreate the exact same domain-aware test split.
extractor = tldextract.TLDExtract(suffix_list_urls=())

def get_domain(url):
    result = extractor(url)
    if result.domain and result.suffix:
        return f"{result.domain}.{result.suffix}".lower()
    return (result.domain or result.subdomain or url).lower()

groups = df["url"].map(get_domain).to_numpy()

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)

train_idx, test_idx = next(
    splitter.split(df["url"], y, groups=groups)
)

X_test = df["url"].iloc[test_idx]
y_test = y[test_idx]

print(f"Test URLs: {len(X_test):,}")
print("Loading saved model...")

model = joblib.load(MODEL_PATH)

print("Predicting test URLs...")
pred = model.predict(X_test)
scores = model.predict_proba(X_test)[:, 1]

results = pd.DataFrame({
    "url": X_test.to_numpy(),
    "true_label": [
        "phishing" if value == 1 else "legitimate"
        for value in y_test
    ],
    "predicted_label": [
        "phishing" if value == 1 else "legitimate"
        for value in pred
    ],
    "phishing_score": scores,
})

results["error_type"] = "correct"

results.loc[
    (y_test == 0) & (pred == 1), "error_type"
] = "false_positive"

results.loc[
    (y_test == 1) & (pred == 0), "error_type"
] = "false_negative"

results.to_csv(OUTPUT_PATH, index=False)

tn, fp, fn, tp = confusion_matrix(
    y_test, pred, labels=[0, 1]
).ravel()

print("\n--- ERROR ANALYSIS SUMMARY ---")
print(f"Correct legitimate: {tn:,}")
print(f"False positives:    {fp:,}")
print(f"False negatives:    {fn:,}")
print(f"Correct phishing:   {tp:,}")

print("\nError counts:")
print(results["error_type"].value_counts().to_string())

print("\n--- FALSE POSITIVE EXAMPLES ---")
fp_rows = results[results["error_type"] == "false_positive"]
print(
    fp_rows.sort_values("phishing_score", ascending=False)
    [["url", "phishing_score"]]
    .head(10).to_string(index=False)
)

print("\n--- FALSE NEGATIVE EXAMPLES ---")
fn_rows = results[results["error_type"] == "false_negative"]
print(
    fn_rows.sort_values("phishing_score")
    [["url", "phishing_score"]]
    .head(10).to_string(index=False)
)

print(f"\nFull report saved to: {OUTPUT_PATH}")
print("No existing model or app files were modified.")
