@echo off
echo ============================================================
echo   SEFF v3 - LLM Fingerprinting Local Application
echo ============================================================
if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
)
call .venv\Scripts\activate
echo Installing dependencies...
pip install -r requirements.txt
if not exist models\seff_v3_bundle.joblib (
    echo Training SEFF v3 classifier bundle...
    python train_model.py
)
echo Launching Streamlit web interface...
streamlit run app.py
pause
