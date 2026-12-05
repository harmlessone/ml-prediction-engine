# ML Prediction Engine
A reproducible supervised-learning benchmark with comparative model selection, diagnostic visualizations and a validated FastAPI inference interface.

```mermaid
flowchart LR
 D[Dataset] --> S[Stratified split]
 S --> T[Training partition]
 T --> C[Five-fold CV and tuning]
 C --> W[Winning pipeline]
 S --> H[Untouched holdout]
 W --> H --> M[Metrics and diagnostics]
 W --> A[Serialized model] --> P[Prediction API]
```
## Run locally
```sh
pip install -r requirements.txt
python benchmark.py > report.json
python analysis_report.py
python -m pytest -q
uvicorn api:app --host 127.0.0.1 --port 8000
```
Open /docs for interactive prediction. POST /predict expects the 30 features in the original scikit-learn dataset order. Class 1 is benign. The dataset contains 569 observations; the split is 455/114 with seed 42. Logistic regression, random forest and histogram gradient boosting compete on training-only mean CV ROC-AUC; the holdout is not used to select the winner. Imputation and scaling occur within each CV fold.

## Evaluation evidence
The CI run exports a fresh report, serialized model and diagnostic plots (ROC, confusion matrix, training-set permutation importance). Use the latest successful Actions artifact rather than relying on the historical results/benchmark.json, which has not been independently confirmed. The Brier score assesses probability error, not proof of calibration. Importance is computed on training data and is descriptive only. This educational dataset is small, not external validation, and is not a clinical diagnostic system.

## Reliability
Tests cover actual training, API startup, valid inference and invalid feature vectors. Docker defaults to offline tests. CI also checks Docker build and installed dependencies. Never load untrusted serialized models. No production deployment or medical utility is claimed.
