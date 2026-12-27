"""
Phase A: baseline transcription of the full EdAcc validation + test splits.

Runs unmodified Whisper over every scored utterance in EdAcc (skipping EdAcc's
IGNORE_TIME_SEGMENT_IN_SCORING marker rows and empty-text rows), logging
per-utterance transcription plus audio-quality proxies (duration, word count,
RMS energy, crest factor, zero-crossing rate) used later as regression
covariates in Phase B.

Output:
    data/edacc_transcriptions.csv - one row per scored utterance

Usage:
    python 01_transcribe_whisper.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import whisper
from datasets import load_dataset, Audio

# --- Config ---
MODEL_SIZE = "medium"
OUTPUT_PATH = Path(r'/mnt/d/whisper_v2/data/edacc_transcriptions.csv')
CHECKPOINT_EVERY = 500


def load_model():
    if torch.cuda.is_available():
        print("CUDA device name:", torch.cuda.get_device_name(0))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Load Whisper {MODEL_SIZE} Model")
    model = whisper.load_model(MODEL_SIZE, device=device)
    return model, device


def transcribe_dataset(model, dataset):
    results = []

    for split in ['validation', 'test']:
        ds = dataset[split]
        for idx, row in enumerate(ds):
            text = row['text']
            if text.strip() == "IGNORE_TIME_SEGMENT_IN_SCORING" or not text.strip():
                continue

            audio = row['audio']['array'].astype(np.float32)
            sr = row['audio']['sampling_rate']

            duration = len(audio) / sr
            n_words = len(text.split())
            rms = float(np.sqrt(np.mean(audio ** 2)))
            cf = float(np.max(np.abs(audio)) / rms) if rms > 0 else 0.0
            zcr = float(np.mean(np.abs(np.diff(np.sign(audio))) > 0))

            try:
                out = model.transcribe(audio, language="en", task="transcribe", fp16=True)
                results.append({
                    'global_idx': len(results), 'speaker': row['speaker'], 'split': split,
                    'accent': row['accent'], 'raw_accent': row['raw_accent'], 'l1': row['l1'],
                    'gender': row['gender'], 'ground_truth': text, 'transcription': out['text'],
                    'duration': duration, 'n_words': n_words, 'rms': rms, 'cf': cf, 'zcr': zcr,
                })

                if len(results) % CHECKPOINT_EVERY == 0:
                    pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)
                    print(f"checkpoint: {len(results)}")
            except Exception as e:
                print(f"Failed on {row['speaker']}: {e}")
                continue

    return results


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    model, device = load_model()

    dataset = load_dataset("edinburghcstr/edacc")
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

    results = transcribe_dataset(model, dataset)

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print(results_df.head())
    print(f"{len(results_df)} transcriptions saved")


if __name__ == "__main__":
    main()