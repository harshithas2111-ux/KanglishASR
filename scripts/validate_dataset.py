
import os
import pandas as pd
import soundfile as sf

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

manifest_path = os.path.join(
    PROJECT,
    "datasets",
    "metadata",
    "kannada_asr_manifest.csv"
)

df = pd.read_csv(manifest_path)

missing_audio = []
invalid_audio = []

for index, row in df.iterrows():

    audio_path = os.path.join(
        PROJECT, row["audio_path"]
    )

    if not os.path.exists(audio_path):
        missing_audio.append(audio_path)
        continue

    try:
        info = sf.info(audio_path)

        if info.samplerate != 16000:
            invalid_audio.append(audio_path)

        if info.channels != 1:
            invalid_audio.append(audio_path)

    except Exception:
        invalid_audio.append(audio_path)

print("=" * 50)
print("DATASET VALIDATION")
print("=" * 50)

print("Total records:", len(df))
print("Missing audio:", len(missing_audio))
print("Invalid audio:", len(invalid_audio))
print("Missing transcripts:", df["transcription"].isna().sum())
print("Empty transcripts:",
      (df["transcription"].astype(str).str.strip() == "").sum())

print("\nSplit distribution:")
print(df["split"].value_counts())

print("\nSample records:")
print(df[["audio_path", "transcription", "split"]].head(5).to_string(index=False))

print("\nValidation completed.")
