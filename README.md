# Heart Disease Prediction

A reproducible, five-phase machine-learning project built around the UCI heart-disease dataset. It cleans and explores patient records, evaluates models trained on Cleveland data, tests them across other hospitals, and provides both a command-line predictor and a small web app.

> **Research and learning only.** The model is not a diagnostic device and must not be used to make medical decisions. Its scores are model outputs, not a patient's confirmed probability of disease.

## Contents

- [Project overview](#project-overview)
- [Quick start](#quick-start)
- [Run the phases individually](#run-the-phases-individually)
- [Predict for one patient](#predict-for-one-patient)
- [Web application](#web-application)
- [Input fields](#input-fields)
- [Project structure](#project-structure)
- [Data and evaluation notes](#data-and-evaluation-notes)

## Project overview

The source dataset contains records from four hospitals. The pipeline uses Cleveland as its training hospital, holds out a stratified portion for internal testing, and evaluates the trained model on the remaining Cleveland records and the other hospitals.

The target is binary: `disease = 1` when the source `num` value is greater than zero, otherwise `disease = 0`. The `id`, `dataset` (hospital), and source `num` columns are not model features. The final model uses ten clinical/demographic inputs; `ca`, `thal`, and `slope` are excluded because they are substantially missing outside Cleveland.

## Quick start

Use Python 3.10 or later. From the repository root, create and activate a virtual environment, then install the project dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the complete workflow:

```bash
python run_all.py
```

This runs all five phases in order and then scores `examples/patient.json`. Phase 3 performs repeated cross-validation and can take noticeably longer than the other phases.

## Run the phases individually

Run these commands from the repository root. Each phase expects the outputs of earlier phases to exist.

| Command | What it does | Main outputs |
| --- | --- | --- |
| `python -m scripts.run_phase1` | Validates, cleans, and explores the raw dataset | `data/processed/heart_clean.csv`, summary tables and plots in `reports/` |
| `python -m scripts.run_phase2` | Creates hospital-aware train/test splits and fits preprocessing on training data | `data/processed/splits/`, `artifacts/preprocessor.joblib` |
| `python -m scripts.run_phase3` | Compares candidate classifiers with repeated stratified cross-validation and saves the model with the best ROC AUC | `reports/cv_results.csv`, `artifacts/model.joblib` |
| `python -m scripts.run_phase4` | Evaluates the saved model on held-out and external-hospital records; selects a high-sensitivity threshold using training data | Test metrics and plots in `reports/`, `artifacts/threshold.json` |
| `python -m scripts.run_phase5` | Calculates model coefficients (when available) and permutation importance by test set | `reports/coefficients.csv`, `reports/importance_by_test_set.csv`, `reports/importance.png` |
| `python -m scripts.run_shap` | Computes exact linear SHAP explanations for the saved logistic-regression model and held-out hospital sets | `reports/shap_global_importance.png`, `reports/shap_global_importance.csv`, `reports/shap_importance_by_test_set.csv`, `reports/shap_local_explanations.csv` |

To rerun just one phase, make sure its required earlier outputs are present. Phase 3 overwrites the selected model, and Phases 4-5 and the SHAP analysis use the saved model and splits.

## Predict for one patient

After completing the pipeline, pass a JSON file to the command-line predictor:

```bash
python predict.py examples/patient.json
```

The command prints the model score, whether the patient is above each saved threshold, and notes about missing or out-of-training-range values. Missing supported inputs are imputed by the fitted preprocessing pipeline. The example file is illustrative, not a clinical recommendation.

## Web application

The web app runs in Docker Compose and includes a React/Vite frontend, FastAPI backend, and PostgreSQL database. Docker Compose must be installed and running.

```bash
docker compose up --build
```

Open [http://localhost:5173](http://localhost:5173). The first build installs dependencies and generates the model artifacts in the container. Stop the services with `Ctrl+C`; use `docker compose down` to remove the containers. The named `pgdata` volume retains saved prediction history across container restarts. To also remove that stored history, run `docker compose down --volumes`.

The web form accepts the supported fields below, permits unknown fields to be left blank, and shows recent checks. Each result also includes the five largest local SHAP contributions, grouped by input field and described as raising or lowering the model score relative to its training baseline. These are model attributions, not causes or medical importance. Predictions and inputs are stored in the local PostgreSQL database configured by `docker-compose.yml`.

## Input fields

The model accepts the following keys. Numeric inputs may be omitted when unknown; categorical values must match one of the listed strings exactly.

| Field | Type / accepted values |
| --- | --- |
| `age` | Number, years |
| `sex` | `Female`, `Male` |
| `cp` | `asymptomatic`, `atypical angina`, `non-anginal`, `typical angina` |
| `trestbps` | Number, resting blood pressure; if supplied, must be greater than 0 |
| `chol` | Number, cholesterol; if supplied, must be greater than 0 |
| `fbs` | `False`, `True` |
| `restecg` | `lv hypertrophy`, `normal`, `st-t abnormality` |
| `thalch` | Number, maximum heart rate |
| `exang` | `False`, `True` |
| `oldpeak` | Number |

Fields outside this list are rejected. See [`examples/patient.json`](examples/patient.json) for a complete example.

## Project structure

```text
.
|-- artifacts/          # Serialized model, preprocessor, and threshold
|-- backend/            # FastAPI service and its dependencies
|-- data/
|   |-- raw/             # Source dataset
|   `-- processed/       # Cleaned dataset and hospital-aware splits
|-- examples/            # Example prediction input
|-- frontend/            # React/Vite web interface
|-- reports/             # Generated tables and plots
|-- scripts/             # Phase 1-5 pipeline entry points
|-- src/                 # Shared data, preprocessing, model, and evaluation code
|-- predict.py           # Command-line prediction entry point
`-- run_all.py           # Runs all phases, then the example prediction
```

## Data and evaluation notes

- Zero cholesterol and resting blood-pressure measurements are treated as missing values. Imputation and scaling/encoding are fitted using training data, not the test sets.
- Splitting is performed within Cleveland: 80% for training and 20% for internal testing. Hungary, Switzerland, and VA Long Beach are held out as external test sets.
- Candidate models include a prior baseline, logistic regression, random forest, gradient boosting, and XGBoost. Selection uses ROC AUC with 5-fold stratified cross-validation repeated 10 times on the Cleveland training split.
- Phase 4 reports a default 0.5 threshold and a second threshold selected from training data to target approximately 85% sensitivity. The achieved test sensitivity may differ.
- The supplied dataset labels 304 rows as Cleveland and 293 as Hungary; the original UCI files list 303 and 294, respectively. The project preserves the supplied labels. Duplicate records (ignoring `id`) are also retained.
- Performance on these datasets does not establish clinical validity or generalization to other populations or settings.
