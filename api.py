from contextlib import asynccontextmanager
import os
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field, FiniteFloat

@asynccontextmanager
async def lifespan(app):
    app.state.model=joblib.load(os.environ.get("MODEL_PATH","model.joblib"))
    yield

app=FastAPI(title="Educational classification benchmark",lifespan=lifespan)

class Features(BaseModel):
    values: list[FiniteFloat] = Field(min_length=30,max_length=30)

@app.get("/health")
def health():
    return {"status":"ready","purpose":"educational benchmark"}

@app.post("/predict")
def predict(data: Features):
    x=np.asarray([data.values])
    return {"class":int(app.state.model.predict(x)[0]),"probability_class_1":float(app.state.model.predict_proba(x)[0,1]),"disclaimer":"Not for clinical use"}
