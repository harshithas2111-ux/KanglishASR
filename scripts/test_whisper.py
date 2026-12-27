import soundfile as sf
import torch
from pathlib import Path
from transformers import pipeline

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

AUDIO_PATH = (
    BASE_DIR / "datasets" / "raw" / "test" / "test_00000_00000.wav"
)

OUTPUT_PATH = BASE_DIR / "outputs" / "whisper_kannada_result.txt"

MODEL_NAME = "vasista22/whisper-kannada-small"

# Use CPU
device = -1

print("Loading Kannada Whisper model...")

transcribe = pipeline(
    task="automatic-speech-recognition",
    model=MODEL_NAME,
    chunk_length_s=30,
    device=device
)

# Set Kannada transcription configuration
transcribe.model.config.forced_decoder_ids = (
    transcribe.tokenizer.get_decoder_prompt_ids(
        language="kn",
        task="transcribe"
    )
)

print("Model loaded successfully!")

# Transcribe audio
print("\nTranscribing audio...")

# Read audio directly without FFmpeg
audio, sample_rate = sf.read(str(AUDIO_PATH))

# Convert stereo audio to mono if necessary
if len(audio.shape) > 1:
    audio = audio.mean(axis=1)

print("Audio loaded successfully!")
print("Sample rate:", sample_rate)

# Transcribe using the Kannada Whisper model
result = transcribe({
    "raw": audio,
    "sampling_rate": sample_rate
})

transcription = result["text"]

print("\n" + "=" * 45)
print("KANNADA WHISPER TRANSCRIPTION")
print("=" * 45)
print(transcription)
print("=" * 45)

# Save result
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH.write_text(
    transcription,
    encoding="utf-8"
)

print("\nSaved to:", OUTPUT_PATH)
