# Project Structure

This repository uses a modular layout.

## ML Modules
- `ml/voice/pipeline.py`
  - Voice preprocessing, transcript handling, feature extraction, and inference.
- `ml/voice/train_xgboost_ensemble.py`
  - Voice model training and model bundle generation.
- `ml/mri/brain_filter.py`
  - MRI quality filtering utilities.

## Configuration
- `configs/ml_paths.py`
  - Centralized paths for model artifacts and notebooks.

## Notebooks
- `notebooks/model_lifestyle_new.ipynb`
- `notebooks/voice_xgboost_ensemble.ipynb`
- `notebooks/model_build.ipynb`

## Regression Tests
- `tests/test_voice_regression.py`
  - Verifies notebook/model paths and voice bundle contract.

## App Modules
- `apps/api/app.py`
  - API app entrypoint utilities.
- `django_app/`
  - Django project and app code (`core`, `mindful_curator`, templates, static files).

## Naming Conventions
- Use `snake_case.py` for modules.
- Keep ML code under `ml/<domain>/`.
- Keep executable training scripts under `ml/<domain>/`.
- Avoid spaces in newly created top-level folders/files.

## Suggested Next Cleanup (Optional)
- Add CI to run `python -m unittest tests/test_voice_regression.py` on every commit.
