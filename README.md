# SEFF v3: Stochastic Entropy Flow Fingerprinting for LLM Identification

An end-to-end machine learning research project and local web application that identifies the architectural family of Large Language Models (**GPT**, **OPT**, **PYTHIA**, **OTHER**) from their deterministic token-level **Relative Entropy Flow Profiles (EFP)**.

---

## Research Overview

Existing entropy-based LLM attribution methods often suffer from vocabulary-size leakage ($H(t)$ scales directly with $\log_2(|V|)$) or high variance under stochastic temperature sampling. **SEFF v3** resolves both limitations:

1. **Vocabulary-Normalized Relative Entropy:**
   $$H_r(t) = \frac{H(t)}{\log_2(|V|)} \in [0, 1]$$
   Removes tokenizer size bias across heterogeneous model families.
2. **Deterministic Greedy Trajectory ($T = 128$):**
   Captures reproducible entropy decay dynamics (`do_sample=False`, `WARMUP=4`) across unseen prompts.
3. **18-Dimensional Multi-Scale Fingerprint:**
   Extracts global statistics ($\mu_r, \sigma^2, \text{IQR}, \min, \max$), lag-1 autocorrelation ($\rho_1$), non-linear exponential decay rate ($\lambda$ from $A e^{-\lambda t} + B$), FFT power spectral entropy ($S_f$), polynomial trajectory geometry (Slope, Curvature), step-to-step stability, and temporal quartile collapse windows ($W_1\text{–}W_4$, Early/Late Decay).
4. **Open-Set Detection:**
   Combines Gradient Boosting posterior probabilities with class-conditional Mahalanobis distance thresholds to flag unfamiliar model families.

---

## Experimental Results (Unseen Test Prompts)

Evaluated across **8 open-source LLMs** (`gpt2`, `distilgpt2`, `opt-125m`, `opt-350m`, `pythia-70m`, `pythia-160m`, `tinyllama`, `phi-2`) with **100 training prompts** (713 samples) and **20 completely unseen test prompts** (140 samples):

| Classifier | 7-Fold Stratified CV | Unseen Test Accuracy |
| :--- | :---: | :---: |
| **Gradient Boosting (Best)** | **89.41% ± 1.21%** | **89.29%** |
| Random Forest | 87.01% ± 2.17% | 87.14% |
| SVM (RBF Kernel) | 79.92% ± 1.78% | 80.00% |

### Per-Family Unseen Test Performance (Gradient Boosting)

| LLM Family | Checkpoints | Precision | Recall | F1-Score | Support |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **GPT** | `gpt2`, `distilgpt2` | 0.97 | 0.85 | 0.91 | 40 |
| **OPT** | `opt-125m`, `opt-350m` | 0.83 | 0.85 | 0.84 | 40 |
| **PYTHIA** | `pythia-70m`, `pythia-160m` | 0.86 | 0.93 | 0.89 | 40 |
| **OTHER** | `tinyllama`, `phi-2` | 0.95 | 1.00 | 0.98 | 20 |

---

## Repository Structure

```text
SEFF-v3-LLM-Fingerprinting/
├── app.py                        # Streamlit web interface (3 interactive tabs)
├── train_model.py                # CLI pipeline to train & export .joblib model bundle
├── requirements.txt              # Python dependencies
├── run_app.bat                   # Windows one-click setup & launch script
├── run_app.sh                    # Linux/macOS one-click setup & launch script
├── backend/
│   ├── __init__.py
│   ├── entropy_extractor.py      # Relative entropy H_r(t) & 18-feature extraction engine
│   ├── classifier.py             # Scaling, GB/RF/SVM models & Mahalanobis open-set detector
│   ├── demo_data.py              # Calibrated benchmark dataset & EFP curve synthesizer
│   └── research_pipeline.py      # Full hardware data-collection script for all 8 LLMs
├── data/
│   └── seff_v3_dataset.csv       # Pre-computed 18-feature benchmark dataset
└── models/
    └── seff_v3_bundle.joblib     # Pre-trained classifier, scaler & open-set detector
```

---

## Quick Start (Local Setup)

### Option 1: One-Click Launcher
* **Windows:** Double-click `run_app.bat` (or run `run_app.bat` in Command Prompt).
* **Linux / macOS:** Run `bash run_app.sh`.

### Option 2: Manual Setup
```bash
git clone <your-repo-url>
cd SEFF-v3-LLM-Fingerprinting
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```
