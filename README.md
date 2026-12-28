# Heart Disease Screening Demo

A small machine-learning project that explores heart-disease records from four hospitals and provides a web app for trying the trained screening model. It is intended for education and experimentation, not for diagnosis or medical decisions.

> **Not a medical device.** The score is a model output, not a confirmed probability that a person has heart disease. Do not use it to make care decisions. If someone has chest pain or other urgent symptoms, seek emergency medical care.

## What the project does

- Trains candidate classifiers using Cleveland records and selects the model with the best cross-validated ROC AUC.
- Evaluates it on a held-out Cleveland sample and records from Hungary, Switzerland, and VA Long Beach.
- Accepts ten demographic and clinical inputs, with unknown values imputed by the saved training pipeline.
- Shows a score, a screening flag, and the five strongest per-patient SHAP contributions. SHAP describes how inputs move this model's output relative to its training baseline; it does not identify causes or medical importance.
- Stores recent web-app checks in PostgreSQL.

The current saved model is logistic regression. SHAP contributions are additive in **log-odds**, not percentage points. Correlated inputs can share or redistribute attribution, and a contribution is not a treatment recommendation.

## Run the web app

Install and start Docker Desktop, then run from the repository root:

```bash
docker compose up --build
```

Open [http://localhost:5173](http://localhost:5173). The build installs backend and frontend dependencies and creates the model artifacts. To stop the app, press `Ctrl+C` or run:

```bash
docker compose down
```

Prediction history is stored in the `pgdata` Docker volume and remains after containers stop. To intentionally remove the database volume and its history, run `docker compose down --volumes`.

## Input fields

Numeric inputs may be left blank if unknown. Categorical values must match the listed options; unsupported fields are rejected.

| Field | Meaning / accepted values |
| --- | --- |
| `age` | Age in years |
| `sex` | `Female`, `Male` |
| `cp` | Chest-pain type: `asymptomatic`, `atypical angina`, `non-anginal`, `typical angina` |
| `trestbps` | Resting blood pressure (mm Hg); if supplied, must be above 0 |
| `chol` | Cholesterol (mg/dl); if supplied, must be above 0 |
| `fbs` | Fasting blood sugar above 120 mg/dl: `False`, `True` |
| `restecg` | Resting ECG: `lv hypertrophy`, `normal`, `st-t abnormality` |
| `thalch` | Maximum heart rate |
| `exang` | Exercise-induced angina: `False`, `True` |
| `oldpeak` | ST depression (oldpeak) |

The command-line example is [`examples/patient.json`](examples/patient.json). After generating the model artifacts, score it with:

```bash
python predict.py examples/patient.json
```

## Model evaluation

The target is `disease = 1` when the source `num` value is greater than zero, otherwise `0`. The model uses Cleveland data for training, with a stratified 80/20 training/internal-test split. The other three hospitals are held out for external evaluation. `id`, hospital, and source `num` are not model inputs. The model uses ten inputs above; `ca`, `thal`, and `slope` are excluded because they are substantially missing outside Cleveland.

| Held-out set | Patients | ROC AUC |
| --- | ---: | ---: |
| Cleveland internal test | 61 | 0.955 |
| Hungary | 293 | 0.878 |
| Switzerland | 123 | 0.752 |
| VA Long Beach | 200 | 0.734 |

ROC AUC measures ranking performance, not calibration or clinical usefulness. Performance varies across hospitals, and these results do not establish that the model generalizes to other populations or care settings. The supplied dataset's hospital labels are retained as-is; duplicate records are also retained.

## Project contents

- `backend/` - FastAPI prediction API and backend dependencies
- `frontend/` - React/Vite web interface
- `data/` - source data and processed train/test splits
- `artifacts/` - saved model, preprocessing pipeline, and threshold
- `reports/` - evaluation outputs and SHAP summaries
- `scripts/`, `src/` - data preparation, model training, evaluation, and analysis code
- `predict.py` - command-line prediction entry point
- `run_all.py` - rebuilds the analysis artifacts and runs the example prediction
