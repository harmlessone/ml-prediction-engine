"""Train-only feature analysis and independent holdout diagnostics."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import RocCurveDisplay, ConfusionMatrixDisplay, brier_score_loss
from sklearn.inspection import permutation_importance
from benchmark import benchmark

def main():
    data=load_breast_cancer()
    x_train,x_test,y_train,y_test=train_test_split(data.data,data.target,test_size=.2,stratify=data.target,random_state=42)
    model,report=benchmark()
    out=Path("diagnostics")
    out.mkdir(exist_ok=True)
    # Importance uses training observations only; not an independent estimate.
    importance=permutation_importance(model,x_train,y_train,n_repeats=5,random_state=42,scoring="roc_auc")
    order=np.argsort(importance.importances_mean)[-10:]
    fig,ax=plt.subplots(figsize=(9,5))
    ax.barh(data.feature_names[order],importance.importances_mean[order])
    ax.set_title("Training-set permutation importance")
    fig.tight_layout()
    fig.savefig(out/"importance.png")
    plt.close(fig)
    for display,name in [(RocCurveDisplay.from_estimator,"roc"),(ConfusionMatrixDisplay.from_estimator,"confusion")]:
        result=display(model,x_test,y_test)
        result.figure_.tight_layout()
        result.figure_.savefig(out/(name+".png"))
        plt.close(result.figure_)
    report["holdout"]["brier_score"]=float(brier_score_loss(y_test,model.predict_proba(x_test)[:,1]))
    report["training_class_counts"]=np.bincount(y_train).tolist()
    report["feature_names"]=data.feature_names.tolist()
    (out/"report.json").write_text(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
