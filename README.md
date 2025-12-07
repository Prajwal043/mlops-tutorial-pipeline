# ML Project – Titanic Classifier (MLOps-ready Skeleton)

This project is a small but production-style machine learning pipeline built for learning **ML Engineering + MLOps**.

It trains a Random Forest model on the Titanic dataset and includes:

- Config-driven training (YAML configs)
- Proper logging to file and console
- Error handling with custom exceptions
- Packaging as a Python module (`ml_project`)
- Reproducible environment via `pyproject.toml`

---

## 🚀 Features

- Load data via a `DataLoader` class
- Preprocess and train with `ModelTrainer`
- All paths & hyperparameters controlled through `configs/train.yaml`
- Logs stored in `logs/app.log`
- Trained model saved to `models/model.pkl`
- Installable with `pip install -e .`

---

## 📂 Project Structure

```text
src/ml_project/
  ├── data_loader.py   # Reads CSV data and validates it
  ├── trainer.py       # Preprocesses, trains, evaluates, saves model
  ├── config.py        # YAML config loader
  ├── logger.py        # Centralized logging utility
  ├── exceptions.py    # Custom error types
configs/
  └── train.yaml       # Paths, train params, model params
run.py                 # Entry point to run the whole pipeline
