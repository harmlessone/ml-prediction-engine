import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer
from train import train
from api import app

@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    model,_=train()
    path=tmp_path_factory.mktemp("model")/"model.joblib"
    joblib.dump(model,path)
    return path

@pytest.fixture
def client(monkeypatch,model_path):
    monkeypatch.setenv("MODEL_PATH",str(model_path))
    with TestClient(app) as c:
        yield c

def test_health(client):
    assert client.get("/health").json()["status"]=="ready"

def test_predict(client):
    x=load_breast_cancer().data[0].tolist()
    r=client.post("/predict",json={"values":x})
    assert r.status_code==200
    assert r.json()["class"] in (0,1)
    assert 0<=r.json()["probability_class_1"]<=1

@pytest.mark.parametrize("values",[[1]*29,[1]*31,["NaN"]*30,["Infinity"]*30,[]])
def test_invalid(client,values):
    assert client.post("/predict",json={"values":values}).status_code==422
