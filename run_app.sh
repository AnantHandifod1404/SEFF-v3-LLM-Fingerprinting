#!/usr/bin/env bash
set -e

echo "============================================================"
echo "  SEFF v3 - LLM Fingerprinting Local Application"
echo "============================================================"

if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

source .venv/bin/activate
echo "Installing dependencies..."
pip install -r requirements.txt

if [ ! -f "models/seff_v3_bundle.joblib" ]; then
    echo "Training SEFF v3 classifier bundle..."
    python train_model.py
fi

echo "Launching Streamlit web interface..."
streamlit run app.py
