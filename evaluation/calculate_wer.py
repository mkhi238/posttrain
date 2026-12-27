"""
Phase B: accent-bias characterization via corpus-pooled WER/CER regression.

Computes per-utterance WER and CER (filler-stripped, text-normalized) from raw
Whisper transcriptions, then tests whether accent group predicts error rate
after controlling for confounds (utterance duration, word count, and audio-quality
proxies: RMS energy, crest factor, zero-crossing rate). Standard errors are
clustered by speaker, since utterances from the same speaker aren't independent
draws (shared voice, recording setup, environment).

This module also defines `strip_fillers`, imported by downstream scripts
(direction extraction, ablation, addition) for consistent WER scoring.

Input:
    data/edacc_transcriptions.csv - raw Whisper output, from transcribe_whisper.py

Outputs:
    data/edacc_wer.csv - per-utterance WER/CER with all confound covariates
    Printed: per-accent WER/CER with bootstrap CIs, and the confound-controlled
             regression results (F-test + significant coefficients) for both
             WER and CER.

Usage:
    python calculate_wer.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from jiwer import process_characters, process_words
from whisper.normalizers import EnglishTextNormalizer

# --- Config ---
TRANSCRIPTIONS_PATH = Path(r'/mnt/d/whisper_v2/data/edacc_transcriptions.csv')
OUTPUT_PATH = Path(r'/mnt/d/whisper_v2/data/edacc_wer.csv')
RESULTS_DIR = Path(r'/mnt/d/whisper_v2/results')

MIN_SPEAKERS_PER_ACCENT = 3
N_BOOTSTRAP = 1000
REFERENCE_ACCENT = 'Mainstream US English'
CONFOUND_COVARIATES = ['duration', 'n_words', 'rms', 'cf', 'zcr']

FILLER_WORDS = {
    'uh', 'um', 'hm', 'hmm', 'mhm', 'mm', 'ah', 'eh', 'er', 'huh',
    'uh-huh', 'uh-uh', 'mm-hmm', 'mm-hm', 'um-hum'
}


def strip_fillers(text):
    """Removes filler words before scoring. Imported by downstream WER scripts."""
    words = text.lower().split()
    return ' '.join(w for w in words if w.strip("'-") not in FILLER_WORDS)


def bootstrap_ci(word_edits, ref_words, n=N_BOOTSTRAP):
    """Bootstrap 95% CI for corpus-pooled WER (resample utterances with replacement)."""
    word_edits = np.array(word_edits)
    ref_words = np.array(ref_words)
    n_samples = len(ref_words)

    wers = []
    for _ in range(n):
        idx = np.random.randint(0, n_samples, n_samples)
        wers.append(word_edits[idx].sum() / ref_words[idx].sum())

    return np.percentile(wers, 2.5), np.percentile(wers, 97.5)


def compute_error_df(df):
    """
    Scores every utterance for WER and CER (filler-stripped, normalized),
    returning a per-utterance dataframe with edit/reference counts included
    for downstream corpus-pooled aggregation.
    """
    norm = EnglishTextNormalizer()
    results = []

    for idx, row in df.iterrows():
        if not row['ground_truth'].strip() or not row['transcription'].strip():
            continue
        try:
            ground_truth = norm(strip_fillers(str(row['ground_truth'])))
            transcription = norm(strip_fillers(str(row['transcription'])))

            pw = process_words(ground_truth, transcription)
            word_edits = pw.substitutions + pw.deletions + pw.insertions
            ref_words = pw.substitutions + pw.deletions + pw.hits
            wer = word_edits / ref_words if ref_words > 0 else 0.0

            pc = process_characters(ground_truth, transcription)
            char_edits = pc.substitutions + pc.deletions + pc.insertions
            ref_char = pc.substitutions + pc.deletions + pc.hits
            cer = char_edits / ref_char if ref_char > 0 else 0.0

            results.append({
                'global_idx': row['global_idx'], 'split': row['split'], 'speaker': row['speaker'],
                'accent': row['accent'], 'raw_accent': row['raw_accent'], 'l1': row['l1'],
                'gender': row['gender'], 'duration': row['duration'], 'n_words': row['n_words'],
                'rms': row['rms'], 'cf': row['cf'], 'zcr': row['zcr'],
                'wer': wer, 'cer': cer,
                'word_edits': word_edits, 'ref_words': ref_words,
                'char_edits': char_edits, 'ref_char': ref_char,
                'word_subs': pw.substitutions, 'word_dels': pw.deletions,
                'word_ins': pw.insertions, 'word_hits': pw.hits,
                'char_subs': pc.substitutions, 'char_dels': pc.deletions,
                'char_ins': pc.insertions, 'char_hits': pc.hits,
                'ground_truth': row['ground_truth'], 'transcription': row['transcription'],
            })
        except Exception as e:
            print(f"Error calculating metrics for sample {idx}: {e}")
            continue

    error_df = pd.DataFrame(results)
    error_df = error_df.dropna(subset=['wer', 'duration', 'n_words', 'rms', 'cf', 'zcr'])
    error_df['wer'] = error_df['word_edits'] / error_df['ref_words'].replace(0, np.nan)
    error_df['cer'] = error_df['char_edits'] / error_df['ref_char'].replace(0, np.nan)
    return error_df


def filter_well_populated_accents(error_df):
    """Keeps only accents with at least MIN_SPEAKERS_PER_ACCENT distinct speakers."""
    speaker_counts = error_df.groupby('accent')['speaker'].nunique()
    well_populated = speaker_counts[speaker_counts >= MIN_SPEAKERS_PER_ACCENT].index
    print(speaker_counts.sort_values(ascending=False))
    print(f"accents with >= {MIN_SPEAKERS_PER_ACCENT} speakers: {list(well_populated)}")

    filtered = error_df[error_df['accent'].isin(well_populated)]
    filtered = filtered[filtered['accent'] != "Don't know"]
    return filtered


def compute_accent_aggregates(error_df):
    """Corpus-pooled WER/CER per accent, with bootstrap 95% CIs."""
    agg = error_df.groupby('accent').agg(
        word_edits=('word_edits', 'sum'), ref_words=('ref_words', 'sum'),
        char_edits=('char_edits', 'sum'), ref_char=('ref_char', 'sum'),
        n_speakers=('speaker', 'nunique')
    ).reset_index()
    agg['wer'] = agg['word_edits'] / agg['ref_words']
    agg['cer'] = agg['char_edits'] / agg['ref_char']

    accent_cis = []
    for accent_name in agg['accent']:
        accent_rows = error_df[error_df['accent'] == accent_name]
        wer_lo, wer_hi = bootstrap_ci(accent_rows['word_edits'], accent_rows['ref_words'])
        cer_lo, cer_hi = bootstrap_ci(accent_rows['char_edits'], accent_rows['ref_char'])
        accent_cis.append({'accent': accent_name, 'wer_lo': wer_lo, 'wer_hi': wer_hi,
                           'cer_lo': cer_lo, 'cer_hi': cer_hi})

    agg = agg.merge(pd.DataFrame(accent_cis), on='accent').sort_values('wer')
    return agg


def run_confound_controlled_regression(error_df, metric):
    """
    Tests whether accent predicts log(metric) after controlling for duration,
    word count, and audio-quality proxies. Standard errors are clustered by
    speaker. Returns the F-test (accent block vs. confounds-only) and the fit model.
    """
    covariates = " + ".join(CONFOUND_COVARIATES)
    full_model = smf.ols(
        f"log_{metric} ~ C(accent, Treatment(reference='{REFERENCE_ACCENT}')) + {covariates}",
        data=error_df
    ).fit(cov_type='cluster', cov_kwds={'groups': error_df['speaker']})

    reduced_model = smf.ols(f"log_{metric} ~ {covariates}", data=error_df).fit()
    f_test = sm.stats.anova_lm(reduced_model, full_model)

    return f_test, full_model


def main():
    df = pd.read_csv(TRANSCRIPTIONS_PATH)
    df = df.dropna(subset=['ground_truth', 'transcription'])
    print(f"Loaded {len(df)} samples")
    print(f"Accents: {df['accent'].nunique()}")

    error_df = compute_error_df(df)
    error_df.to_csv(OUTPUT_PATH, index=False)

    filtered_df = filter_well_populated_accents(error_df)
    agg = compute_accent_aggregates(filtered_df)

    display_agg = agg.rename(columns={'wer': 'wer (sample, non-bootstrapped)',
                                       'cer': 'cer (sample, non-bootstrapped)'})
    print(display_agg[['accent', 'wer (sample, non-bootstrapped)', 'wer_lo', 'wer_hi',
                        'cer (sample, non-bootstrapped)', 'cer_lo', 'cer_hi', 'n_speakers']])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    filtered_df = filtered_df.copy()
    filtered_df['log_wer'] = np.log1p(filtered_df['wer'])
    filtered_df['log_cer'] = np.log1p(filtered_df['cer'])
    filtered_df['accent'] = filtered_df['accent'].astype('category')

    pd.set_option('display.max_colwidth', None)
    model_cols = ['log_wer', 'log_cer', 'accent', *CONFOUND_COVARIATES, 'speaker']
    filtered_df = filtered_df.dropna(subset=model_cols).reset_index(drop=True)

    f_test_wer, full_wer = run_confound_controlled_regression(filtered_df, 'wer')
    print("WER regression F-Test Result")
    print(f_test_wer)
    print("WER regression beta's and p-value on beta")
    print(pd.DataFrame({
        'coef': full_wer.params[full_wer.pvalues < 0.05],
        'p_value': full_wer.pvalues[full_wer.pvalues < 0.05]
    }))

    f_test_cer, full_cer = run_confound_controlled_regression(filtered_df, 'cer')
    print("CER regression F-Test Result")
    print(f_test_cer)
    print("CER regression beta's and p-value on beta")
    print(pd.DataFrame({
        'coef': full_cer.params[full_cer.pvalues < 0.05],
        'p_value': full_cer.pvalues[full_cer.pvalues < 0.05]
    }))


if __name__ == "__main__":
    main()