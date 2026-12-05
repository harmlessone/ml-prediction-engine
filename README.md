# Supervised ML classification benchmark
Three candidate algorithms evaluated using stratified five-fold cross-validation on the training partition only. Imputation and scaling are inside each pipeline to avoid preprocessing leakage. Hyperparameters are selected by mean CV ROC-AUC; the winning model alone is evaluated on the untouched holdout.

## Previously reported results (reproduction pending)
Previously reported for Python 3.13.5 and scikit-learn 1.8.0; independent reproduction is required on the bundled Wisconsin Breast Cancer dataset (455 training / 114 held-out observations). See [raw report](results/benchmark.json).

| Candidate | CV ROC-AUC |
|---|---:|
| Logistic regression | 0.995872 |
| Random forest | 0.990454 |
| Histogram gradient boosting | 0.993292 |

Selected logistic regression (C=1): holdout accuracy 0.982456, F1 0.986111, ROC-AUC 0.995370. Confusion matrix: [[41,1],[1,71]]. Class 1 represents benign samples. This is a small educational benchmark; no clinical utility or external generalization is claimed.

## Reproduce and serve locally
```sh
pip install -r requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmark.py
uvicorn api:app --host 127.0.0.1 --port 8000
```
Open /docs to explore the API. Feature ordering is the original dataset's feature_names. Never deserialize an untrusted model.joblib. No public deployment is claimed. Future work: external validation, calibration, uncertainty analysis and monitored authenticated deployment.
