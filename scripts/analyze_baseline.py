
import os
import pandas as pd

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR, "outputs", "whisper_full_test_results.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
ERROR_FILE = os.path.join(OUTPUT_DIR, "baseline_error_analysis.csv")

# Load results
df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

print("\n========== KANNADA ASR BASELINE ANALYSIS ==========")

print("\nTotal samples:", len(df))

# Check missing values
print("\nMissing values:")
print(df[["reference", "prediction", "WER", "CER"]].isnull().sum())

# Overall metrics
print("\n========== OVERALL PERFORMANCE ==========")
print("Mean WER:", round(df["WER"].mean() * 100, 2), "%")
print("Mean CER:", round(df["CER"].mean() * 100, 2), "%")
print("Corpus WER: 17.70 %")
print("Corpus CER: 5.29 %")

# Exact matches
exact_matches = (df["WER"] == 0).sum()

print("\nExact matches:", exact_matches)
print("Incorrect predictions:", len(df) - exact_matches)
print(
    "Exact match percentage:",
    round(exact_matches / len(df) * 100, 2),
    "%"
)

# Categorize errors
def classify_error(wer):
    if wer == 0:
        return "Correct"
    elif wer <= 0.10:
        return "Low Error"
    elif wer <= 0.25:
        return "Moderate Error"
    else:
        return "High Error"

df["error_category"] = df["WER"].apply(classify_error)

print("\n========== ERROR DISTRIBUTION ==========")
print(df["error_category"].value_counts())

# Highest WER samples
print("\n========== TOP 20 MOST DIFFICULT SAMPLES ==========")

top_errors = df.sort_values("WER", ascending=False).head(20)

for _, row in top_errors.iterrows():
    print("\nAudio:", row["audio_path"])
    print("WER:", round(row["WER"] * 100, 2), "%")
    print("Reference:", row["reference"])
    print("Prediction:", row["prediction"])
    print("-" * 70)

# Save detailed analysis
df.sort_values("WER", ascending=False).to_csv(
    ERROR_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nAnalysis saved successfully!")
print("Output:", ERROR_FILE)
