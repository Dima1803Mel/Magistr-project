import sys
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field

import os
import mlflow
from prometheus_fastapi_instrumentator import Instrumentator


ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.models import manager


@asynccontextmanager
async def lifespan(app: FastAPI):
    manager.load_all()
    yield


app = FastAPI(
    title="ML & DL Regression Comparison API",
    version="1.2.0",
    lifespan=lifespan,
)

Instrumentator().instrument(app).expose(app)

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))


class CaliforniaInput(BaseModel):
    MedInc: float = Field(3.87)
    HouseAge: float = Field(28.0)
    AveRooms: float = Field(5.4)
    AveBedrms: float = Field(1.05)
    Population: float = Field(1425.0)
    AveOccup: float = Field(3.0)
    Latitude: float = Field(35.63)
    Longitude: float = Field(-119.57)


class MedicalInput(BaseModel):
    age: int = Field(30, ge=18, le=100)
    sex: Literal["male", "female"] = Field("male")
    bmi: float = Field(28.5, ge=10.0, le=60.0)
    children: int = Field(1, ge=0, le=10)
    smoker: Literal["yes", "no"] = Field("no")
    region: Literal["northeast", "northwest", "southeast", "southwest"] = Field("southwest")


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "loaded_models": {ds: list(models.keys()) for ds, models in manager.registry.items()},
    }


@app.post("/compare/california")
def compare_california(payload: CaliforniaInput):
    results = manager.predict_all("california", payload.model_dump())
    return {"dataset": "California Housing", "results": results}


@app.post("/compare/medical")
def compare_medical(payload: MedicalInput):
    results = manager.predict_all("medical", payload.model_dump())
    return {"dataset": "Medical Cost Insurance", "results": results}
