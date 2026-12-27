# Heart disease pipeline: all 5 phases

## Run
Everything at once: `python run_all.py` (after installing requirements). Or step by step:

    pip install -r requirements.txt
    python run_phase1.py
    python run_phase2.py
    python run_phase3.py
    python run_phase4.py
    python run_phase5.py
    python predict.py examples/patient.json

## What it does
- Checks columns, ids and target values.
- Turns zero cholesterol and zero blood pressure into missing values.
- Adds `disease` (1 if `num` > 0).
- Writes `data/processed/heart_clean.csv` and tables and plots in `reports/`.


## Phase 2
- Trains on 80% of Cleveland; tests on the other 20% and on each other hospital.
- Leaves out `ca`, `thal` and `slope`.
- Median / most frequent imputation, scaling and one-hot encoding, fitted on training rows only.
- Cholesterol is entirely missing in Switzerland, so every Swiss patient gets the Cleveland median.

## Phase 3
- Compares a baseline, logistic regression, random forest, gradient boosting and XGBoost.
- Uses 5-fold cross-validation repeated 10 times on the training rows only.
- Picks by ROC AUC. Scores for tuned models are slightly optimistic.
- Writes `reports/cv_results.csv` and saves the best pipeline to `artifacts/model.joblib`.

## Phase 4
- Tests the saved model on held-out Cleveland patients and the other three hospitals.
- Reports two cut-offs: 0.5, and one chosen on training data for about 85% sensitivity.
- Recall, precision, F1 and confusion matrix counts are in `reports/test_by_cutoff.csv`;
  plots are in `reports/confusion_matrices.png`.
- AUC comes with a 95% bootstrap interval.
- Do not retune the model after reading these results; they would stop being fair tests.

## Phase 5
- `reports/coefficients.csv` and `reports/importance_by_test_set.csv` show what drives predictions.
- `predict.py` scores one patient from a JSON file. Unknown fields can be left out.
- Coefficients describe this model, not causes of heart disease.

## Data notes
- The file tags 304 rows Cleveland and 293 Hungary; the original UCI files have 303 and 294.
  The tag is left as supplied.
- Repeated rows (ignoring `id`) are kept: they are also in the original files.
- `id`, `dataset` and `num` must not be used as model inputs.

## Phases
1. Loading, cleaning, exploration (done)
2. Train/test split by hospital and preprocessing (done)
3. Model training and cross-validation (done)
4. Testing on the other hospitals (done)
5. Model explanation, saving and prediction script (done)

For learning and research only, not for medical decisions.

## Web app
`docker compose up --build`, then open http://localhost:5173
