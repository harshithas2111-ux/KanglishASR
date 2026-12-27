import os
import glob
import pyarrow.parquet as pq

downloads = os.path.join(
    os.environ["USERPROFILE"], "Downloads"
)

files = glob.glob(os.path.join(downloads, "train*.parquet"))

if not files:
    print("No training Parquet files found in Downloads.")
    raise SystemExit

table = pq.read_table(files[0], columns=["audio"])

audio = table.column("audio")[0].as_py()

print("Audio record found:", audio is not None)

if audio:
    audio_bytes = audio.get("bytes")

    print("Audio bytes available:", audio_bytes is not None)

    if audio_bytes:
        print("Audio size:", len(audio_bytes), "bytes")
        print("File signature:", audio_bytes[:16])

        output_path = os.path.join(
            os.environ["USERPROFILE"],
            "OneDrive", "Documents", "Desktop",
            "Kanglish_ASR", "outputs", "sample_audio.wav"
        )

        with open(output_path, "wb") as f:
            f.write(audio_bytes)

        print("Sample saved to:", output_path)