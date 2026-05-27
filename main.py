from fastapi import FastAPI, Request
from pydantic import BaseModel
from sqlalchemy import create_engine, text
import redis
import os
import joblib
import numpy as np
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
import time

app = FastAPI(title="ML API with VPN + Metrics")

# Env vars
DATABASE_URL = os.getenv("DATABASE_URL")
REDIS_URL = os.getenv("REDIS_URL")

# DB + Redis
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
redis_client = redis.Redis.from_url(REDIS_URL)

# ML Model
try:
    model = joblib.load("model.joblib")
except:
    from sklearn.linear_model import LogisticRegression
    X = np.array([[0, 0], [1, 1]])
    y = [0, 1]
    model = LogisticRegression().fit(X, y)
    joblib.dump(model, "model.joblib")


# Prometheus Metrics
REQUEST_COUNT = Counter("app_requests_total", "Total requests", ["method", "endpoint"])
REQUEST_LATENCY = Histogram("app_request_latency_seconds", "Request latency", ["endpoint"])
PREDICTION_COUNT = Counter("app_predictions_total", "Total predictions made", ["result"])


class Features(BaseModel):
    x1: float
    x2: float


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    latency = time.time() - start_time
    REQUEST_COUNT.labels(request.method, request.url.path).inc()
    REQUEST_LATENCY.labels(request.url.path).observe(latency)
    return response


@app.get("/")
def root():
    return {"msg": "ML API is alive and routed through VPN!"}


@app.post("/predict")
def predict(data: Features):
    features = np.array([[data.x1, data.x2]])
    prediction = model.predict(features)[0]
    PREDICTION_COUNT.labels(str(prediction)).inc()
    redis_client.set("last_prediction", int(prediction))
    return {"prediction": int(prediction)}


@app.get("/db-test")
def db_test():
    with engine.connect() as conn:
        result = conn.execute(text("SELECT 1")).scalar()
    return {"db_connection": result}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
