
import os
import glob
import pandas as pd
import pyarrow.parquet as pq

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DOWNLOADS = os.path.join(
    os.environ["USERPROFILE"], "Downloads"
)

TRAIN_DIR = os.path.join(PROJECT, "datasets", "raw", "train")
TEST_DIR = os.path.join(PROJECT, "datasets", "raw", "test")
METADATA_DIR = os.path.join(PROJECT, "datasets", "metadata")

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(TEST_DIR, exist_ok=True)
os.makedirs(METADATA_DIR, exist_ok=True)

parquet_files = sorted(
    glob.glob(os.path.join(DOWNLOADS, "*.parquet"))
)

if not parquet_files:
    raise FileNotFoundError("No Parquet files found in Downloads.")

manifest = []
total_saved = 0
total_failed = 0

print("=" * 55)
print("KANNADA ASR DATASET PREPARATION")
print("=" * 55)

for parquet_path in parquet_files:

    filename = os.path.basename(parquet_path)
    split = "train" if filename.startswith("train") else "test"

    output_dir = TRAIN_DIR if split == "train" else TEST_DIR

    print(f"\nProcessing: {filename}")

    parquet_file = pq.ParquetFile(parquet_path)

    row_number = 0

    for batch in parquet_file.iter_batches(
        batch_size=32,
        columns=[
            "id",
            "num_samples",
            "audio",
            "transcription",
            "raw_transcription"
        ]
    ):

        for record in batch.to_pylist():

            audio = record["audio"]
            audio_bytes = audio.get("bytes") if audio else None

            if not audio_bytes:
                total_failed += 1
                row_number += 1
                continue

            # Use split, shard name and row number
            # to avoid filename collisions.
            shard = filename.split("-")[1]

            audio_filename = (
                f"{split}_{shard}_{row_number:05d}.wav"
            )

            audio_path = os.path.join(
                output_dir, audio_filename
            )

            try:
                with open(audio_path, "wb") as f:
                    f.write(audio_bytes)

                relative_path = os.path.relpath(
                    audio_path, PROJECT
                )

                num_samples = record["num_samples"]
                sample_rate = 16000

                manifest.append({
                    "audio_path": relative_path,
                    "transcription": record["transcription"],
                    "raw_transcription": record["raw_transcription"],
                    "split": split,
                    "record_id": record["id"],
                    "num_samples": num_samples,
                    "sample_rate": sample_rate,
                    "duration_seconds": num_samples / sample_rate
                })

                total_saved += 1

            except OSError as error:
                print("Could not save:", audio_filename, error)
                total_failed += 1

            row_number += 1

    print("Completed:", filename)

manifest_path = os.path.join(
    METADATA_DIR, "kannada_asr_manifest.csv"
)

df = pd.DataFrame(manifest)

df.to_csv(
    manifest_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 55)
print("DATASET PREPARATION COMPLETED")
print("=" * 55)

print("Audio files saved:", total_saved)
print("Records skipped/failed:", total_failed)
print("Training records:", (df["split"] == "train").sum())
print("Testing records:", (df["split"] == "test").sum())
print("Total duration (hours):",
      round(df["duration_seconds"].sum() / 3600, 2))
print("Manifest saved:", manifest_path)
