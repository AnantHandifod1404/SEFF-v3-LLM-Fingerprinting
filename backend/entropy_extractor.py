"""
SEFF v3 — Relative Entropy Flow Profile (EFP) & 18-Feature Extraction Module.

Core research implementation:
- Normalizes token-level Shannon entropy by log2(|V|) to eliminate vocabulary-size bias.
- Uses deterministic greedy decoding (do_sample=False) for reproducible EFP trajectories.
- Extracts 18 statistical, spectral, exponential decay, and temporal window features.
"""

from __future__ import annotations

import warnings
import numpy as np
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore")

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


MODELS = {
    # GPT family
    "gpt2": "gpt2",
    "distilgpt2": "distilgpt2",
    # OPT family
    "opt-125m": "facebook/opt-125m",
    "opt-350m": "facebook/opt-350m",
    # PYTHIA family
    "pythia-70m": "EleutherAI/pythia-70m",
    "pythia-160m": "EleutherAI/pythia-160m",
    # OTHER architectures
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "phi-2": "microsoft/phi-2",
}

LIGHTWEIGHT_MODELS = {
    "gpt2": "gpt2",
    "distilgpt2": "distilgpt2",
    "opt-125m": "facebook/opt-125m",
    "pythia-70m": "EleutherAI/pythia-70m",
    "pythia-160m": "EleutherAI/pythia-160m",
}

GEN_STEPS = 128
WARMUP = 4

FEATURE_NAMES = [
    "μ_r (mean)",
    "σ² (variance)",
    "ρ₁ (autocorr)",
    "λ (decay)",
    "S_f (spectral entropy)",
    "IQR",
    "Slope",
    "Curvature",
    "Entropy Drop (W1-W4)",
    "W1 (early)",
    "W2 (early-mid)",
    "W3 (late-mid)",
    "W4 (late)",
    "Max Entropy",
    "Min Entropy",
    "Stability",
    "Early Decay",
    "Late Decay",
]

N_FEAT = len(FEATURE_NAMES)  # 18 features


def _exp_decay(t: np.ndarray, A: float, lam: float, B: float) -> np.ndarray:
    """Exponential decay model: H_r(t) = A * exp(-lambda * t) + B."""
    return A * np.exp(-lam * t) + B


def fit_exponential_decay(efp: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """
    Fit exponential decay curve to an EFP trajectory.
    Returns (A, lambda, B, fitted_curve).
    """
    T = len(efp)
    t_arr = np.arange(T, dtype=float)
    try:
        A0 = float(max(efp[0] - efp[-1], 1e-5))
        B0 = float(max(efp[-1], 1e-5))
        po, _ = curve_fit(
            _exp_decay,
            t_arr,
            efp,
            p0=[A0, 0.05, B0],
            bounds=([0.0, 0.0, 0.0], [2.0, 5.0, 1.0]),
            maxfev=3000,
        )
        A, lam, B = float(po[0]), float(np.clip(po[1], 0.0, 5.0)), float(po[2])
        fitted = _exp_decay(t_arr, A, lam, B)
        return A, lam, B, fitted
    except Exception:
        return 0.0, 0.0, float(np.mean(efp)), np.full(T, float(np.mean(efp)))


def relative_entropy(logits_1d, vocab_size: int) -> float:
    """
    Compute vocabulary-normalized Shannon entropy H_r(t) = H(t) / log2(|V|) in [0, 1].
    """
    if HAS_TRANSFORMERS and isinstance(logits_1d, torch.Tensor):
        with torch.no_grad():
            probs = torch.softmax(logits_1d.float(), dim=-1)
        p = probs.cpu().numpy().astype(np.float64)
    else:
        logits = np.asarray(logits_1d, dtype=np.float64)
        logits = logits - np.max(logits)
        exp_l = np.exp(logits)
        p = exp_l / np.sum(exp_l)

    p = np.clip(p, 1e-15, 1.0)
    H = float(-np.sum(p * np.log2(p)))
    H_max = float(np.log2(max(vocab_size, 2)))
    return float(np.clip(H / H_max, 0.0, 1.0))


def collect_efp(
    model,
    tokenizer,
    prompt: str,
    n_steps: int = GEN_STEPS,
    warmup: int = WARMUP,
) -> tuple[np.ndarray | None, str]:
    """
    Run deterministic greedy generation (do_sample=False) and record the
    Relative Entropy Flow Profile H_r(t) across decoding steps.

    Returns:
        (efp_array, generated_text)
    """
    if not HAS_TRANSFORMERS:
        raise RuntimeError("PyTorch and Transformers are required for live LLM generation.")

    vocab_size = getattr(tokenizer, "vocab_size", None) or model.config.vocab_size
    try:
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=64,
        ).to(model.device)

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=n_steps,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated_text = tokenizer.decode(out.sequences[0], skip_special_tokens=True)

        if out.scores is None or len(out.scores) <= warmup:
            return None, generated_text

        efp = np.array(
            [
                relative_entropy(out.scores[t][0], vocab_size)
                for t in range(warmup, len(out.scores))
            ],
            dtype=np.float64,
        )
        return (efp if len(efp) >= 8 else None), generated_text
    except Exception as exc:
        print(f"collect_efp error: {exc}")
        return None, ""


def extract_features(efp: np.ndarray) -> np.ndarray:
    """
    Extract the 18 SEFF v3 fingerprint features from a 1D Relative Entropy Flow Profile.
    """
    efp = np.asarray(efp, dtype=np.float64).ravel()
    try:
        T = len(efp)
        if T < 8:
            return np.zeros(N_FEAT, dtype=np.float64)

        t_arr = np.arange(T, dtype=float)

        # 1. Statistical features
        mu_r = float(np.mean(efp))
        sigma2 = float(np.var(efp))

        rho1 = 0.0
        if T > 5:
            cc = np.corrcoef(efp[:-1], efp[1:])
            if not np.any(np.isnan(cc)):
                rho1 = float(np.clip(cc[0, 1], -1.0, 1.0))

        # 2. Exponential decay fit parameter (lambda)
        _, lam, _, _ = fit_exponential_decay(efp)

        # 3. Spectral entropy (FFT power spectrum)
        fft_amp = np.abs(np.fft.rfft(efp - efp.mean())) ** 2
        fft_amp[0] = 0.0
        total = fft_amp.sum()
        if total > 1e-15:
            p_spec = np.clip(fft_amp / total, 1e-15, 1.0)
            S_f = float(
                -np.sum(p_spec * np.log2(p_spec)) / np.log2(max(len(p_spec), 2))
            )
        else:
            S_f = 0.0

        # 4. Robust spread
        iqr = float(np.percentile(efp, 75) - np.percentile(efp, 25))

        # 5. Linear slope & quadratic curvature
        try:
            slope = float(np.polyfit(t_arr, efp, 1)[0])
        except Exception:
            slope = 0.0

        try:
            curvature = float(np.polyfit(t_arr, efp, 2)[0])
        except Exception:
            curvature = 0.0

        # 6. Temporal quartile windows (W1..W4) & entropy drop
        q = T // 4
        W1 = float(np.mean(efp[0:q]))
        W2 = float(np.mean(efp[q : 2 * q]))
        W3 = float(np.mean(efp[2 * q : 3 * q]))
        W4 = float(np.mean(efp[3 * q :]))
        drop = W1 - W4

        # 7. Extremes & step-to-step stability
        max_val = float(np.max(efp))
        min_val = float(np.min(efp))
        stability = float(np.std(np.diff(efp)))

        # 8. Early vs late decay gradients
        idx = min(10, T - 1)
        early_decay = float(efp[0] - efp[idx])
        late_decay = float(efp[idx] - efp[-1])

        feat = np.array(
            [
                mu_r,
                sigma2,
                rho1,
                lam,
                S_f,
                iqr,
                slope,
                curvature,
                drop,
                W1,
                W2,
                W3,
                W4,
                max_val,
                min_val,
                stability,
                early_decay,
                late_decay,
            ],
            dtype=np.float64,
        )

        assert len(feat) == N_FEAT, f"Expected {N_FEAT} features, got {len(feat)}"
        return np.nan_to_num(feat, nan=0.0, posinf=1.0, neginf=0.0)
    except AssertionError:
        raise
    except Exception as exc:
        print(f"extract_features warning: {exc}")
        return np.zeros(N_FEAT, dtype=np.float64)


def run_live_huggingface_efp(model_id: str, prompt: str, n_steps: int = GEN_STEPS):
    """
    Helper to load a HuggingFace CausalLM model on CPU/CUDA and extract its EFP + 18 features.
    """
    if not HAS_TRANSFORMERS:
        raise RuntimeError(
            "Install `torch` and `transformers` to run live HuggingFace model generation."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    model.eval()

    efp, generated_text = collect_efp(model, tokenizer, prompt, n_steps=n_steps)
    if efp is None:
        raise ValueError("Generated sequence too short to extract EFP (need >= 8 tokens after warmup).")

    features = extract_features(efp)
    return efp, features, generated_text, device
