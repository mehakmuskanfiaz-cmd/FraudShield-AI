# FraudShield AI
**Intelligent Transaction Security & Risk Intelligence**

**Live demo:** https://fraudshield-detector.streamlit.app/

A PyTorch neural network that scores credit card transactions for fraud risk, tracked with MLflow,
tuned with Optuna and explored through a Streamlit dashboard. Predictions are risk assessments, not proof of fraud.

## Problem and objectives
Fraud is very rare, so a model can be over 99% accurate while catching nothing. The goals are to find fraud with
good precision and recall, give a probability and risk level, track experiments and present the results clearly.
This is a **binary classification** task (0 = legitimate, 1 = fraud).

## Dataset
[Kaggle credit card fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 transactions,
492 frauds (0.173%), no missing values. Features are `Time`, `V1`–`V28` (anonymised PCA components) and `Amount`.
There are 1,081 duplicate rows; after removing them 283,726 rows remain, with 473 frauds.
Split (stratified): train 198,608 (331 frauds), validation 42,559 (71), test 42,559 (71).

## Technology
Python, Pandas, NumPy, PyTorch, scikit-learn, Optuna, MLflow, Databricks (optional), Plotly, Matplotlib,
Seaborn, Streamlit, pytest.

## Architecture
```
CSV -> validate -> remove duplicates -> split -> log(Amount) + scale (fit on train)
    -> PyTorch network (tuned by Optuna, tracked in MLflow)
    -> Platt calibration + F1 threshold (validation data) -> Streamlit dashboard
```

## Folder structure
```
src/        data, preprocessing, EDA, model, training, evaluation, tuning, prediction, tracking
app/        dashboard.py, components/, views/ (seven pages), requirements.txt (cloud)
tests/      automated tests
notebooks/  exploratory analysis
data/       raw/, processed/
models/     saved model and scaler
artifacts/  plots, reports, metrics
docs/       screenshots
```

## Dashboard pages
Overview, Transactions, Fraud Detection, Model Performance, Neural Network, Experiments and Risk Analytics.

## Deep learning model
Initial design: 30 → 64 → 32 → 1 (`config.yaml`). Optuna's selected final model:

**30 → 128 (ReLU) → 64 (ReLU) → Dropout 0.38 → 1**, 12,289 trainable parameters.

Loss `BCEWithLogitsLoss` with `pos_weight`, Adam, learning rate 0.000433, batch size 256,
weight decay 1.2e-6, early stopping (patience 7) on validation PR-AUC.

## MLflow
Experiment `FraudShield-AI` logs parameters, metrics, artifacts and Optuna trials to `mlflow.db`.
The best model is registered locally as `FraudShield-ANN`.

### Optional: track runs on Databricks
```powershell
python -c "import mlflow; mlflow.login()"
$env:MLFLOW_TRACKING_URI="databricks"
$env:DATABRICKS_EMAIL="<your Databricks email>"
python -m src.train --params artifacts/reports/best_params.json
```
Runs and model files are logged to Databricks; model registration is skipped there.
Never commit your access token.

## Installation (Windows, tested with Python 3.14)
```powershell
git clone https://github.com/aiengineer75-max/FraudShield-AI.git
cd FraudShield-AI
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
A compressed copy of the dataset (`data/raw/creditcard.csv.gz`) and the trained model are included,
so the dashboard can be started directly:

```powershell
streamlit run app/dashboard.py
```

The online app runs on Streamlit Community Cloud with Python 3.12, using `app/requirements.txt`.

## Train from scratch
The included `mlflow.db` holds folder paths from the original computer, so delete it before training on another one.

```powershell
python main.py
python -m src.eda
python -m src.preprocessing
python -m src.train
python -m src.tune --trials 20
python -m src.train --params artifacts/reports/best_params.json
python -m src.predict data/processed/test_raw.csv
mlflow ui --backend-store-uri sqlite:///mlflow.db   # second terminal
python -m pytest -q
```

## Results (unseen test set, threshold 0.219)
| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| 0.9992 | 0.7500 | 0.8028 | 0.7755 | 0.9584 | 0.7700 |

| | Predicted legitimate | Predicted fraud |
|---|---|---|
| Actual legitimate | 42,469 | 19 |
| Actual fraud | 14 | 57 |

Compared with the first 64-32 model, the tuned model caught 57 frauds instead of 51, with 19 false alarms
instead of 16. PR-AUC stayed about the same (0.772 to 0.770).

## Limitations
- Overfitting: final-epoch training loss was 0.016 and validation loss 3.59. The best PR-AUC epoch was saved.
- Only 71 frauds in validation and in test, so scores can change noticeably between runs or splits.
- The split is random, not by time, so real future performance may be lower.
- Anonymised features prevent human-readable explanations.

## Screenshots
![Overview](docs/screenshots/overview.png)
![Fraud detection](docs/screenshots/fraud_detection.png)
![Model performance](docs/screenshots/model_performance.png)
![Neural network](docs/screenshots/neural_network.png)
![MLflow](docs/screenshots/mlflow.png)

## Future improvements
Time-based validation, stronger regularisation, comparison with tree-based models such as XGBoost,
permutation feature importance and monitoring for data drift.

mehak muskan, rabia, noor