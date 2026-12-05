import json
import platform
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

def benchmark():
    X,y=load_breast_cancer(return_X_y=True)
    a,b,c,d=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    candidates={
        'logistic':(LogisticRegression(max_iter=2000),{'model__C':[.1,1,10]}),
        'random_forest':(RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1),{'model__max_depth':[3,6,None]}),
        'hist_gradient_boosting':(HistGradientBoostingClassifier(random_state=42),{'model__max_leaf_nodes':[7,15,31]})}
    searches={}
    for name,(model,grid) in candidates.items():
        pipe=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',model)])
        search=GridSearchCV(pipe,grid,cv=cv,scoring='roc_auc',n_jobs=1).fit(a,c)
        searches[name]=search
    winner=max(searches,key=lambda n:searches[n].best_score_)
    fitted=searches[winner].best_estimator_
    pred=fitted.predict(b)
    report={'python':platform.python_version(),'sklearn':sklearn.__version__,'seed':42,'train_rows':len(a),'test_rows':len(b),'cv_roc_auc':{n:float(s.best_score_) for n,s in searches.items()},'selected':winner,'best_params':searches[winner].best_params_,'holdout':{'accuracy':accuracy_score(d,pred),'f1':f1_score(d,pred),'roc_auc':roc_auc_score(d,fitted.predict_proba(b)[:,1]),'confusion_matrix':confusion_matrix(d,pred).tolist()}}
    return fitted,report

if __name__=='__main__':
    import joblib
    model,report=benchmark()
    joblib.dump(model,'model.joblib')
    print(json.dumps(report,indent=2))
