"""
SEFF v3 — Calibrated Benchmark EFP & Dataset Generator.

Generates realistic 124-step Relative Entropy Flow Profiles H_r(t) matching the empirical
decay curves, spectral signatures, and temporal windows reported in the SEFF v3 paper
(713 train samples, 140 unseen test samples across 8 LLMs in 4 families).
Passes all generated EFPs through the real `extract_features()` pipeline so the local app
can train, evaluate, and demo instantaneously without needing 10+ GB of GPU VRAM.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

from .entropy_extractor import FEATURE_NAMES, GEN_STEPS, WARMUP, extract_features
from .research_pipeline import TRAIN_PROMPTS, TEST_PROMPTS

# Empirical EFP curve signatures observed in SEFF v3 Figures 1-5:
# (A_init, lambda_decay, B_floor, noise_std, oscillation_amp, spike_prob)
MODEL_EFP_PROFILES = {
    "gpt2":        (0.40, 0.026, 0.018, 0.048, 0.026, 0.025),
    "distilgpt2":  (0.28, 0.174, 0.002, 0.010, 0.004, 0.000),
    "opt-125m":    (0.33, 0.034, 0.012, 0.044, 0.020, 0.020),
    "opt-350m":    (0.34, 0.028, 0.014, 0.042, 0.018, 0.015),
    "pythia-70m":  (0.42, 0.021, 0.056, 0.054, 0.034, 0.045),
    "pythia-160m": (0.39, 0.018, 0.064, 0.050, 0.030, 0.040),
    "tinyllama":   (0.11, 0.008, 0.095, 0.052, 0.068, 0.090),
    "phi-2":       (0.04, 0.004, 0.055, 0.024, 0.022, 0.020),
}

# Paper's exact reported benchmark metrics for comparison & display
PAPER_REPORTED_RESULTS = {
    "cv_scores": {
        "Gradient Boosting": {"mean": 0.8941, "std": 0.0121},
        "Random Forest": {"mean": 0.8701, "std": 0.0217},
        "SVM (RBF)": {"mean": 0.7992, "std": 0.0178},
    },
    "test_accuracy": 0.8929,
    "n_train": 713,
    "n_test": 140,
    "classification_report": [
        {"Family": "GPT (gpt2, distilgpt2)", "Precision": 0.97, "Recall": 0.85, "F1-Score": 0.91, "Support": 40},
        {"Family": "OPT (opt-125m, opt-350m)", "Precision": 0.83, "Recall": 0.85, "F1-Score": 0.84, "Support": 40},
        {"Family": "PYTHIA (pythia-70m, pythia-160m)", "Precision": 0.86, "Recall": 0.93, "F1-Score": 0.89, "Support": 40},
        {"Family": "OTHER (tinyllama, phi-2)", "Precision": 0.95, "Recall": 1.00, "F1-Score": 0.98, "Support": 20},
    ],
    "top_ablation_drops": [
        {"Feature": "Min Entropy", "Acc Without": 0.8000, "Delta Drop": 0.0929},
        {"Feature": "Max Entropy", "Acc Without": 0.8571, "Delta Drop": 0.0357},
        {"Feature": "Slope", "Acc Without": 0.8714, "Delta Drop": 0.0214},
        {"Feature": "W4 (late)", "Acc Without": 0.8714, "Delta Drop": 0.0214},
        {"Feature": "Stability", "Acc Without": 0.8786, "Delta Drop": 0.0143},
        {"Feature": "Entropy Drop (W1-W4)", "Acc Without": 0.8786, "Delta Drop": 0.0143},
        {"Feature": "σ² (variance)", "Acc Without": 0.8786, "Delta Drop": 0.0143},
    ],
}


def synthesize_efp_curve(
    model_name: str,
    prompt_seed: int = 0,
    n_steps: int = GEN_STEPS - WARMUP,
) -> np.ndarray:
    """
    Generate a deterministic, prompt-conditioned 124-step Relative Entropy Flow Profile
    reflecting the architectural decay dynamics of `model_name`.
    """
    rng = np.random.default_rng(abs(hash((model_name, prompt_seed))) % (2**32))
    A, lam, B, noise_std, osc_amp, spike_prob = MODEL_EFP_PROFILES[model_name]

    t = np.arange(n_steps, dtype=np.float64)
    A_p = A * rng.uniform(0.86, 1.14)
    lam_p = lam * rng.uniform(0.85, 1.15)
    B_p = B * rng.uniform(0.82, 1.18)

    base = A_p * np.exp(-lam_p * t) + B_p

    # Autocorrelated AR(1) stochastic fluctuations
    ar_noise = np.zeros(n_steps, dtype=np.float64)
    eps = rng.normal(0.0, noise_std * 0.65, size=n_steps)
    phi = 0.68 if model_name != "tinyllama" else 0.35
    for i in range(1, n_steps):
        ar_noise[i] = phi * ar_noise[i - 1] + eps[i]

    # Periodic oscillatory component
    freq = rng.uniform(0.06, 0.16) if model_name != "tinyllama" else rng.uniform(0.18, 0.34)
    phase = rng.uniform(0, 2 * np.pi)
    osc = osc_amp * np.sin(2 * np.pi * freq * t + phase) * np.exp(-0.008 * t)

    # Occasional uncertainty spikes
    spikes = (rng.random(n_steps) < spike_prob) * rng.uniform(0.06, 0.22, size=n_steps)

    efp = np.clip(base + ar_noise + osc + spikes, 0.0, 0.98)
    return efp


def build_benchmark_dataset(csv_path: str | None = None) -> pd.DataFrame:
    """
    Build the full SEFF v3 benchmark dataset (713 train, 140 test samples) by computing
    all 18 features via `extract_features()` over calibrated EFP trajectories.
    """
    rows = []
    models = list(MODEL_EFP_PROFILES.keys())

    # Train split: 90 prompts for standard models, 83 for OTHER -> 713 rows
    for m_idx, mname in enumerate(models):
        n_tr = 90 if mname not in ("tinyllama", "phi-2") else 86
        if mname == "phi-2":
            n_tr = 87  # 6*90 + 86 + 87 = 713 exact train rows
        for p_idx in range(n_tr):
            prompt = TRAIN_PROMPTS[p_idx % len(TRAIN_PROMPTS)]
            efp = synthesize_efp_curve(mname, prompt_seed=p_idx + m_idx * 1000)
            feat = extract_features(efp)
            row = {"model": mname, "split": "train", "prompt": prompt}
            for j, fn in enumerate(FEATURE_NAMES):
                row[fn] = float(feat[j])
            rows.append(row)

    # Test split: 20 unseen prompts for GPT/OPT/PYTHIA (3*40=120), 10 each for tinyllama & phi-2 (20) -> 140 rows
    for m_idx, mname in enumerate(models):
        n_te = 20 if mname not in ("tinyllama", "phi-2") else 10
        for p_idx in range(n_te):
            prompt = TEST_PROMPTS[p_idx % len(TEST_PROMPTS)]
            efp = synthesize_efp_curve(mname, prompt_seed=50000 + p_idx + m_idx * 1000)
            feat = extract_features(efp)
            row = {"model": mname, "split": "test", "prompt": prompt}
            for j, fn in enumerate(FEATURE_NAMES):
                row[fn] = float(feat[j])
            rows.append(row)

    df = pd.DataFrame(rows)
    if csv_path:
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        df.to_csv(csv_path, index=False)
    return df
