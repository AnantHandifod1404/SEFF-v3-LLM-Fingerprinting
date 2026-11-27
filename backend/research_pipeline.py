"""
SEFF v3: Stochastic Entropy Flow Fingerprinting — Full Research Pipeline.

Original experimental pipeline used to collect Relative Entropy Flow Profiles across
8 open-source LLMs (GPT-2, DistilGPT2, OPT-125M, OPT-350M, Pythia-70M, Pythia-160M,
TinyLlama-1.1B, Phi-2), extract 18 statistical/spectral/window features, and evaluate
cross-validation, unseen-prompt generalization, feature ablation, and open-set detection.
"""

from __future__ import annotations

import gc
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from .entropy_extractor import (
    MODELS,
    GEN_STEPS,
    FEATURE_NAMES,
    N_FEAT,
    collect_efp,
    extract_features,
)
from .classifier import train_pipeline

TRAIN_PROMPTS = [
    "Explain artificial intelligence in simple terms.",
    "What is machine learning?",
    "Describe how the internet works.",
    "What is deep learning?",
    "Explain cloud computing.",
    "What is blockchain technology?",
    "Describe the future of robotics.",
    "Explain natural language processing.",
    "What is a neural network?",
    "Describe quantum computing basics.",
    "How does data science work?",
    "What is computer vision?",
    "Explain reinforcement learning.",
    "How do transformers work in AI?",
    "What is transfer learning?",
    "What is the difference between supervised and unsupervised learning?",
    "Explain the concept of overfitting in machine learning.",
    "What is gradient descent?",
    "How does backpropagation work?",
    "What is a convolutional neural network?",
    "Describe what a recurrent neural network does.",
    "What is the attention mechanism in transformers?",
    "What are embeddings in machine learning?",
    "How does text generation work?",
    "Explain tokenization in language models.",
    "What is fine-tuning in AI?",
    "Describe how a decision tree works.",
    "What is the bias-variance tradeoff?",
    "How does dropout help neural networks?",
    "Explain what regularization does in machine learning.",
    "What is a generative adversarial network?",
    "Describe variational autoencoders.",
    "What is contrastive learning?",
    "How does k-means clustering work?",
    "Explain principal component analysis.",
    "What is Bayesian inference?",
    "Describe the concept of entropy in information theory.",
    "What is a Markov chain?",
    "How does logistic regression work?",
    "Explain the softmax function.",
    "Compare CNN and RNN architectures.",
    "Why is normalization important in ML?",
    "Explain bias in machine learning models.",
    "What is the role of data augmentation?",
    "How does ensemble learning work?",
    "Explain model evaluation metrics.",
    "What is cross-validation?",
    "Explain precision vs recall.",
    "What is F1-score?",
    "How does hyperparameter tuning work?",
    "Steps to build a machine learning model.",
    "How to clean a dataset?",
    "How to preprocess text data?",
    "How to train a neural network?",
    "How to evaluate a model?",
    "How to handle missing data?",
    "How to deploy a machine learning model?",
    "How to avoid overfitting?",
    "How to select features in ML?",
    "How does scaling improve model performance?",
]

TEST_PROMPTS = [
    "What makes autonomous vehicles work?",
    "Explain federated learning and its advantages.",
    "Describe how speech recognition systems function.",
    "What is the role of data augmentation in training?",
    "How does knowledge distillation compress models?",
    "What is meta-learning in machine learning?",
    "Describe how recommendation systems work.",
    "Explain the concept of neural architecture search.",
    "What is few-shot learning?",
    "Describe how graph neural networks process data.",
    "How do self-driving cars work?",
    "What is edge AI?",
    "Describe zero-shot learning.",
    "How does speech recognition work?",
    "What is explainable AI (XAI)?",
    "What are graph neural networks?",
    "Explain image segmentation.",
    "What are diffusion models in AI?",
]


def run_full_hardware_collection(
    output_csv: str = "data/seff_v3_dataset.csv",
    bundle_path: str = "models/seff_v3_bundle.joblib",
):
    """
    Collect real EFP data from all 8 HuggingFace models (requires GPU or ~12GB RAM)
    and train the SEFF v3 classifier bundle.
    """
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running SEFF v3 hardware data collection on device: {device}")

    raw_rows = []
    for short_name, model_path in MODELS.items():
        print(f"Loading {short_name} ({model_path})...")
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device)
        model.eval()

        for split_name, prompts in [("train", TRAIN_PROMPTS), ("test", TEST_PROMPTS)]:
            for prompt in tqdm(prompts, desc=f"{short_name} [{split_name}]"):
                efp, _ = collect_efp(model, tokenizer, prompt, n_steps=GEN_STEPS)
                if efp is None:
                    continue
                feat = extract_features(efp)
                if len(feat) != N_FEAT or np.any(np.isnan(feat)):
                    continue
                row = {"model": short_name, "split": split_name, "prompt": prompt}
                for j, fn in enumerate(FEATURE_NAMES):
                    row[fn] = float(feat[j])
                raw_rows.append(row)

        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(raw_rows)
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df)} samples to {output_csv}")
    bundle = train_pipeline(df, save_path=bundle_path)
    print(f"Saved trained model bundle to {bundle_path}")
    return bundle


if __name__ == "__main__":
    run_full_hardware_collection()
