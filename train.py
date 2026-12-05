import argparse
import json
from pathlib import Path
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

def train():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, stratify=y, random_state=42)
    pipeline = Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler()),
                         ("model", LogisticRegression(max_iter=2000))])
    search = GridSearchCV(pipeline, {"model__C":[.01,.1,1,10]},
                         scoring="roc_auc",
                         cv=StratifiedKFold(5, shuffle=True, random_state=42))
    search.fit(X_train, y_train)
    pred = search.predict(X_test)
    metrics = {"accuracy":accuracy_score(y_test,pred),
               "f1":f1_score(y_test,pred),
               "roc_auc":roc_auc_score(y_test,search.predict_proba(X_test)[:,1]),
               "confusion_matrix":confusion_matrix(y_test,pred).tolist(),
               "best_params":search.best_params_}
    return search.best_estimator_, metrics

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("artifacts"))
    args = p.parse_args()
    model, metrics = train()
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model,args.output/"model.joblib")
    (args.output/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))
