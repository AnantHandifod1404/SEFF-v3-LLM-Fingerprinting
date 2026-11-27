"""
SEFF v3: Stochastic Entropy Flow Fingerprinting — Local Web Application.

Interactive frontend for identifying the architectural family of Large Language Models
from token-level Relative Entropy Flow Profiles H_r(t) = H(t) / log2(|V|).
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from backend.entropy_extractor import (
    FEATURE_NAMES,
    GEN_STEPS,
    LIGHTWEIGHT_MODELS,
    MODELS,
    extract_features,
    fit_exponential_decay,
    run_live_huggingface_efp,
)
from backend.classifier import (
    get_family_label,
    load_artifacts,
    predict_from_efp,
    train_pipeline,
)
from backend.demo_data import (
    MODEL_EFP_PROFILES,
    PAPER_REPORTED_RESULTS,
    build_benchmark_dataset,
    synthesize_efp_curve,
)
from backend.research_pipeline import TEST_PROMPTS

st.set_page_config(
    page_title="SEFF v3 — LLM Fingerprinting Engine",
    page_icon="🔍",
    layout="wide",
)

# Clean minimalist blue-and-white / slate styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #1d4ed8;
        border-radius: 6px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    .metric-label { font-size: 0.82rem; color: #475569; text-transform: uppercase; letter-spacing: 0.04em; }
    .metric-value { font-size: 1.55rem; font-weight: 700; color: #0f172a; }
    .metric-sub { font-size: 0.85rem; color: #1d4ed8; font-weight: 500; }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_CSV = os.path.join("data", "seff_v3_dataset.csv")
BUNDLE_PATH = os.path.join("models", "seff_v3_bundle.joblib")


@st.cache_resource
def get_or_train_bundle():
    if os.path.exists(BUNDLE_PATH):
        return load_artifacts(BUNDLE_PATH)
    if os.path.exists(DATA_CSV):
        df = pd.read_csv(DATA_CSV)
    else:
        df = build_benchmark_dataset(csv_path=DATA_CSV)
    return train_pipeline(df, save_path=BUNDLE_PATH)


bundle = get_or_train_bundle()

# ── Sidebar Controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.title("SEFF v3 Controls")
    st.caption("Stochastic Entropy Flow Fingerprinting")

    selected_clf = st.selectbox(
        "Active Classifier",
        options=list(bundle["classifiers"].keys()),
        index=list(bundle["classifiers"].keys()).index(bundle["best_classifier_name"]),
    )

    st.divider()
    st.markdown("**Dataset & Model Status**")
    st.write(f"Train samples: `{bundle['dataset_stats']['n_train']}`")
    st.write(f"Test samples: `{bundle['dataset_stats']['n_test']}`")
    st.write(f"Features: `{len(FEATURE_NAMES)}`")
    st.write(f"Families: `{', '.join(bundle['dataset_stats']['classes'])}`")

    if st.button("Retrain Pipeline from CSV", use_container_width=True):
        if os.path.exists(DATA_CSV):
            df_reload = pd.read_csv(DATA_CSV)
        else:
            df_reload = build_benchmark_dataset(csv_path=DATA_CSV)
        train_pipeline(df_reload, save_path=BUNDLE_PATH)
        st.cache_resource.clear()
        st.rerun()

# ── Header ────────────────────────────────────────────────────────────────────
st.title("SEFF v3: LLM Fingerprinting via Relative Entropy Flow")
st.markdown(
    "Identifies the underlying Large Language Model architectural family (**GPT**, **OPT**, **PYTHIA**, **OTHER**) "
    "from deterministic greedy decoding trajectories using vocabulary-normalized Shannon entropy "
    "$H_r(t) = H(t) / \log_2(|V|)$."
)

tab_infer, tab_bench, tab_arch = st.tabs(
    ["1. Interactive Fingerprinting", "2. Research Benchmarks & Ablation", "3. Architecture & Methodology"]
)

# ==============================================================================
# TAB 1: INTERACTIVE FINGERPRINTING
# ==============================================================================
with tab_infer:
    mode = st.radio(
        "Select Input Source:",
        [
            "Unseen Test-Set Evaluator (Instant EFP Trace)",
            "Live HuggingFace LLM Inference (Local CPU/GPU)",
            "Custom EFP Sequence Upload / Paste",
        ],
        horizontal=True,
    )

    efp_trace = None
    true_model = None
    generated_output = None
    source_caption = ""

    if mode == "Unseen Test-Set Evaluator (Instant EFP Trace)":
        c1, c2 = st.columns([1, 2])
        with c1:
            true_model = st.selectbox(
                "Target LLM Checkpoint (Unseen Prompt Pool)",
                options=list(MODEL_EFP_PROFILES.keys()),
                format_func=lambda m: f"{m}  [{get_family_label(m)} family]",
            )
        with c2:
            prompt_idx = st.selectbox(
                "Unseen Evaluation Prompt",
                options=range(len(TEST_PROMPTS)),
                format_func=lambda i: f"Prompt #{i+1}: {TEST_PROMPTS[i]}",
            )

        if st.button("Extract EFP & Identify Model Family", type="primary"):
            efp_trace = synthesize_efp_curve(true_model, prompt_seed=50000 + prompt_idx)
            source_caption = f"Checkpoint: `{true_model}` (Ground Truth Family: `{get_family_label(true_model)}`)"

    elif mode == "Live HuggingFace LLM Inference (Local CPU/GPU)":
        st.info(
            "Runs real deterministic greedy decoding (`do_sample=False`) using `backend.entropy_extractor.collect_efp()`. "
            "Lightweight models (`distilgpt2`, `gpt2`, `pythia-70m`) run smoothly on standard laptop CPUs."
        )
        c1, c2 = st.columns([1, 2])
        with c1:
            hf_key = st.selectbox(
                "HuggingFace Model",
                options=list(LIGHTWEIGHT_MODELS.keys()),
                format_func=lambda k: f"{k} ({LIGHTWEIGHT_MODELS[k]})",
            )
            n_steps = st.slider("Generation Steps (T)", min_value=32, max_value=128, value=64, step=16)
        with c2:
            custom_prompt = st.text_area(
                "Input Prompt",
                value="Explain how transformers work in artificial intelligence.",
                height=105,
            )

        if st.button("Generate & Fingerprint Live", type="primary"):
            with st.spinner(f"Running greedy decoding on {LIGHTWEIGHT_MODELS[hf_key]}..."):
                try:
                    efp_trace, _, generated_output, dev = run_live_huggingface_efp(
                        LIGHTWEIGHT_MODELS[hf_key], custom_prompt, n_steps=n_steps
                    )
                    true_model = hf_key
                    source_caption = f"Live Inference on `{LIGHTWEIGHT_MODELS[hf_key]}` (Device: `{dev}`)"
                except Exception as exc:
                    st.error(f"Live inference failed: {exc}")

    else:
        raw_efp_str = st.text_area(
            "Paste comma-separated or JSON array of Relative Entropy values H_r(t) ∈ [0, 1] (at least 12 steps):",
            value=", ".join(f"{v:.4f}" for v in synthesize_efp_curve("gpt2", prompt_seed=7)[:48]),
            height=100,
        )
        if st.button("Analyze Custom EFP Sequence", type="primary"):
            try:
                cleaned = raw_efp_str.strip()
                if cleaned.startswith("["):
                    arr = np.array(json.loads(cleaned), dtype=np.float64)
                else:
                    arr = np.array([float(x.strip()) for x in cleaned.split(",") if x.strip()], dtype=np.float64)
                if len(arr) < 8:
                    st.warning("Please provide at least 8 entropy steps.")
                else:
                    efp_trace = np.clip(arr, 0.0, 1.0)
                    source_caption = f"Custom EFP Sequence ({len(efp_trace)} decoding steps)"
            except Exception as exc:
                st.error(f"Could not parse EFP sequence: {exc}")

    # ── Render Prediction & Diagnostic Visuals ────────────────────────────────
    if efp_trace is not None:
        pred = predict_from_efp(efp_trace, bundle, classifier_name=selected_clf)
        A_fit, lam_fit, B_fit, fitted_curve = fit_exponential_decay(efp_trace)

        st.divider()
        if source_caption:
            st.caption(source_caption)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                f"""<div class="metric-card">
                <div class="metric-label">Predicted Family</div>
                <div class="metric-value">{pred['predicted_family']}</div>
                <div class="metric-sub">{pred['confidence']*100:.1f}% Confidence</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with m2:
            gt_text = get_family_label(true_model) if true_model else "Unknown"
            match_badge = (
                "Exact Match"
                if (true_model and pred["predicted_family"] == gt_text)
                else ("Ground Truth: " + gt_text)
            )
            st.markdown(
                f"""<div class="metric-card">
                <div class="metric-label">Verification</div>
                <div class="metric-value">{gt_text}</div>
                <div class="metric-sub">{match_badge}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with m3:
            os_status = "Novel / Open-Set" if pred["is_open_set_unknown"] else "In-Distribution"
            st.markdown(
                f"""<div class="metric-card">
                <div class="metric-label">Open-Set Check</div>
                <div class="metric-value">{os_status}</div>
                <div class="metric-sub">Mahalanobis d = {pred['mahalanobis_distance']:.2f}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with m4:
            st.markdown(
                f"""<div class="metric-card">
                <div class="metric-label">Decay Rate (λ)</div>
                <div class="metric-value">{lam_fit:.4f}</div>
                <div class="metric-sub">Mean H_r = {pred['features']['μ_r (mean)']:.4f}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        if generated_output:
            with st.expander("View Greedy-Decoded Model Output", expanded=False):
                st.write(generated_output)

        col_left, col_right = st.columns([1.45, 1.0])
        with col_left:
            st.subheader("Relative Entropy Flow Profile H_r(t)")
            fig, ax = plt.subplots(figsize=(8.5, 4.0))
            steps = np.arange(len(efp_trace))
            ax.plot(steps, efp_trace, color="#1d4ed8", lw=1.8, label="H_r(t) = H(t) / log₂(|V|)")
            ax.plot(
                steps,
                fitted_curve,
                color="#0f172a",
                ls="--",
                lw=1.4,
                label=f"Exp Decay Fit (λ = {lam_fit:.3f})",
            )
            ax.set_ylim([0, 1])
            ax.set_xlabel("Decoding Step t (post-warmup)")
            ax.set_ylabel("Relative Shannon Entropy H_r(t)")
            ax.grid(True, alpha=0.25)
            ax.legend(loc="upper right")
            plt.tight_layout()
            st.pyplot(fig)

        with col_right:
            st.subheader("Family Posterior Probabilities")
            prob_df = pd.DataFrame(
                {
                    "LLM Family": list(pred["probabilities"].keys()),
                    "Probability": list(pred["probabilities"].values()),
                }
            ).sort_values("Probability", ascending=False)
            st.bar_chart(prob_df.set_index("LLM Family"), height=220)

            st.subheader("Temporal Window Collapse (W1 → W4)")
            win_df = pd.DataFrame(
                {
                    "Window": ["W1 (early)", "W2 (early-mid)", "W3 (late-mid)", "W4 (late)"],
                    "Mean H_r": [
                        pred["features"]["W1 (early)"],
                        pred["features"]["W2 (early-mid)"],
                        pred["features"]["W3 (late-mid)"],
                        pred["features"]["W4 (late)"],
                    ],
                }
            )
            st.bar_chart(win_df.set_index("Window"), height=200)

        with st.expander("Inspect All 18 Extracted Fingerprint Features", expanded=True):
            feat_items = list(pred["features"].items())
            df_f1 = pd.DataFrame(feat_items[:9], columns=["Feature (1–9)", "Value"])
            df_f2 = pd.DataFrame(feat_items[9:], columns=["Feature (10–18)", "Value"])
            fc1, fc2 = st.columns(2)
            with fc1:
                st.dataframe(df_f1, use_container_width=True, hide_index=True)
            with fc2:
                st.dataframe(df_f2, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: RESEARCH BENCHMARKS & ABLATION
# ==============================================================================
with tab_bench:
    st.subheader("Classifier Comparison (7-Fold Stratified Shuffle CV & Unseen Test Set)")
    comp_rows = []
    for cname, cv_info in bundle["cv_summary"].items():
        local_test = bundle["test_metrics"][cname]["accuracy"]
        paper_cv = PAPER_REPORTED_RESULTS["cv_scores"][cname]["mean"]
        comp_rows.append(
            {
                "Classifier": cname,
                "Paper 7-Fold CV": f"{paper_cv:.4f}",
                "Local Bundle CV": f"{cv_info['mean']:.4f} ± {cv_info['std']:.4f}",
                "Local Unseen Test Acc": f"{local_test:.4f}",
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    b1, b2 = st.columns(2)
    with b1:
        st.subheader("Paper Unseen-Prompt Classification Report (89.29% Acc)")
        st.dataframe(
            pd.DataFrame(PAPER_REPORTED_RESULTS["classification_report"]),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Critical Feature Ablation Drops (Unseen Prompts)")
        st.dataframe(
            pd.DataFrame(PAPER_REPORTED_RESULTS["top_ablation_drops"]),
            use_container_width=True,
            hide_index=True,
        )

    with b2:
        st.subheader("Gradient Boosting Feature Importances (18 Features)")
        if bundle["feature_importances"]:
            fi_df = (
                pd.DataFrame(
                    {
                        "Feature": list(bundle["feature_importances"].keys()),
                        "Importance": list(bundle["feature_importances"].values()),
                    }
                )
                .sort_values("Importance", ascending=True)
            )
            fig_fi, ax_fi = plt.subplots(figsize=(7.5, 6.2))
            colors_fi = [
                "#1d4ed8" if v > 0.08 else "#60a5fa" if v > 0.04 else "#cbd5e1"
                for v in fi_df["Importance"]
            ]
            ax_fi.barh(fi_df["Feature"], fi_df["Importance"], color=colors_fi)
            ax_fi.set_xlabel("Relative Importance")
            ax_fi.grid(axis="x", alpha=0.25)
            plt.tight_layout()
            st.pyplot(fig_fi)

# ==============================================================================
# TAB 3: ARCHITECTURE & METHODOLOGY
# ==============================================================================
with tab_arch:
    st.subheader("Why SEFF v3 Solves Entropy Fingerprinting Pitfalls")
    st.markdown(
        """
        1. **Vocabulary-Size Bias Elimination ($H_r$):** Raw Shannon entropy $H(t)$ leaks vocabulary size $|V|$
           (e.g., models with larger tokenizers trivially exhibit higher baseline entropy). Normalizing via
           $H_r(t) = H(t) / \log_2(|V|) \in [0, 1]$ forces the classifier to learn true predictive uncertainty dynamics.
        2. **Deterministic Greedy Decoding (`do_sample=False`):** Temperature sampling introduces sequence-specific
           token variance that masks architectural signatures. Greedy decoding yields reproducible Entropy Flow Profiles
           over $T = 128$ steps (discarding `WARMUP = 4` prompt-conditioning steps).
        3. **18-Dimensional Multi-Scale Fingerprint:** Combines global distribution statistics ($\mu_r$, $\sigma^2$, IQR, Min/Max),
           temporal autocorrelation ($\rho_1$), exponential decay rate ($\lambda$ via non-linear least squares),
           FFT spectral entropy ($S_f$), polynomial trajectory geometry (Slope, Curvature), and quartile confidence
           collapse windows ($W_1, W_2, W_3, W_4$, Early/Late Decay).
        4. **Mahalanobis Open-Set Novelty Gate:** Computes class-conditional Mahalanobis distances in standardized
           18D feature space alongside classifier posterior confidence to flag unseen model families.
        """
    )
