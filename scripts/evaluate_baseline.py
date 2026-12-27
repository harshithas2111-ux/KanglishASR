
import pandas as pd
import soundfile as sf
import re
from pathlib import Path
from transformers import pipeline
from jiwer import wer, cer

BASE_DIR = Path(__file__).resolve().parent.parent

MANIFEST = BASE_DIR / "datasets" / "metadata" / "kannada_asr_manifest.csv"
OUTPUT = BASE_DIR / "outputs" / "baseline_evaluation.csv"

MODEL_NAME = "vasista22/whisper-kannada-small"

# Evaluate only 10 test samples initially
df = pd.read_csv(MANIFEST)
test_df = df[df["split"] == "test"].head(10)

print("Loading Kannada Whisper model...")

transcriber = pipeline(
    "automatic-speech-recognition",
    model=MODEL_NAME,
    device=-1
)

transcriber.model.config.forced_decoder_ids = (
    transcriber.tokenizer.get_decoder_prompt_ids(
        language="kn",
        task="transcribe"
    )
)

def normalize(text):
    text = str(text).strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text

results = []

print("\nStarting evaluation of 10 samples...\n")

for index, row in test_df.iterrows():

    audio_path = BASE_DIR / str(row["audio_path"])

    audio, sample_rate = sf.read(str(audio_path))

    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    prediction = transcriber({
        "raw": audio,
        "sampling_rate": sample_rate
    })["text"]

    reference = str(row["transcription"])

    sample_wer = wer(
        normalize(reference),
        normalize(prediction)
    )

    sample_cer = cer(
        normalize(reference),
        normalize(prediction)
    )

    results.append({
        "audio_path": str(row["audio_path"]),
        "reference": reference,
        "prediction": prediction,
        "WER": sample_wer,
        "CER": sample_cer
    })

    print(f"Sample {len(results)}/10 completed")
    print("WER:", round(sample_wer, 4))
    print("CER:", round(sample_cer, 4))
    print("-" * 40)

result_df = pd.DataFrame(results)

result_df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print("\n========== EVALUATION SUMMARY ==========")
print("Samples evaluated:", len(results))
print("Average WER:", round(result_df["WER"].mean(), 4))
print("Average CER:", round(result_df["CER"].mean(), 4))
print("Results saved to:", OUTPUT)
