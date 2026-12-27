
import os
import glob
import pandas as pd
import pyarrow.parquet as pq

DOWNLOADS = os.path.join(
    os.environ["USERPROFILE"], "Downloads"
)

parquet_files = glob.glob(
    os.path.join(DOWNLOADS, "*.parquet")
)

train_frames = []
test_frames = []

print("=" * 55)
print("KANNADA ASR DATASET INSPECTION")
print("=" * 55)

for file in sorted(parquet_files):

    table = pq.read_table(
        file,
        columns=[
            "id",
            "num_samples",
            "path",
            "transcription",
            "raw_transcription",
            "gender",
            "language"
        ]
    )

    df = table.to_pandas()

    if os.path.basename(file).startswith("train"):
        train_frames.append(df)
    else:
        test_frames.append(df)

    print("\nFile:", os.path.basename(file))
    print("Records:", len(df))
    print("Empty transcripts:",
          df["transcription"].isna().sum()
          + (df["transcription"].astype(str).str.strip() == "").sum())

    print("Sample audio paths:")
    print(df["path"].head(3).to_list())

train = pd.concat(train_frames, ignore_index=True)
test = pd.concat(test_frames, ignore_index=True)

print("\n" + "=" * 55)
print("OVERALL STATISTICS")
print("=" * 55)

print("Training records:", len(train))
print("Testing records:", len(test))

total = pd.concat([train, test], ignore_index=True)

duration_hours = total["num_samples"].sum() / 16000 / 3600

print("Estimated total duration:", round(duration_hours, 2), "hours")

print("Empty transcripts:",
      total["transcription"].isna().sum()
      + (total["transcription"].astype(str).str.strip() == "").sum())

print("Duplicate IDs:", total["id"].duplicated().sum())

print("Duplicate audio paths:", total["path"].duplicated().sum())

print("Duplicate transcripts:",
      total["transcription"].duplicated().sum())

print("\nGender distribution:")
print(total["gender"].value_counts(dropna=False))

print("\nTraining/testing ID overlap:",
      len(set(train["id"]) & set(test["id"])))

print("\nSample count statistics:")
print(total["num_samples"].describe())

print("\nSample transcriptions:")
print(total[["transcription", "raw_transcription"]].head(10).to_string(index=False))

print("\n" + "=" * 55)
print("K A N G L I S H  C S V")
print("=" * 55)

csv_path = os.path.join(DOWNLOADS, "Train_Kanglish.csv")

if os.path.exists(csv_path):

    kanglish = pd.read_csv(csv_path)

    print("Total rows:", len(kanglish))
    print("\nTag distribution:")
    print(kanglish["tag"].value_counts(dropna=False))

    print("\nDuplicate words:",
          kanglish["word"].duplicated().sum())

    print("\nMissing values:")
    print(kanglish.isnull().sum())

else:
    print("Train_Kanglish.csv not found.")

print("\nINSPECTION COMPLETED")
