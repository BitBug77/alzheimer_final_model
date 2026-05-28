from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_ARTIFACTS = {
    "lifestyle": REPO_ROOT / "alzheimers_xgb_pipeline.pkl",
    "mri": REPO_ROOT / "best_model.keras",
    "voice_ensemble": REPO_ROOT / "voice_xgb_ensemble.pkl",
}

NOTEBOOKS = {
    "lifestyle_training": REPO_ROOT / "notebooks" / "model_lifestyle_new.ipynb",
    "voice_training": REPO_ROOT / "notebooks" / "voice_xgboost_ensemble.ipynb",
    "mri_training": REPO_ROOT / "notebooks" / "model_build.ipynb",
}
