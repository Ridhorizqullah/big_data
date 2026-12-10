# -*- coding: utf-8 -*-
"""
FastAPI Inference Microservice backed by Apache Spark MLlib (PySpark).
Loads saved PipelineModel, LogisticRegressionModel, and NaiveBayesModel once at startup.
"""
import json
import logging
import os
import time
import uuid
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pyspark.ml import PipelineModel
from pyspark.ml.classification import LogisticRegressionModel, NaiveBayesModel
from pyspark.sql import SparkSession

from preprocessing import add_boosted_text_columns, clean_text_py

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("pyspark-inference-api")

MODEL_DIR = os.getenv("PYSPARK_MODEL_DIR", "/app/saved_models/v2")

app = FastAPI(
    title="PySpark Job Classification Inference API",
    version="2.0.0",
    description="Dedicated PySpark MLlib inference service decoupled from Vercel/Streamlit.",
)

# Global runtime state loaded once at startup
state = {
    "spark": None,
    "pipeline": None,
    "lr_model": None,
    "nb_model": None,
    "labels": [],
    "version_tag": "v2.0-pyspark-l2",
    "ready": False,
    "startup_error": None,
}


class JobInput(BaseModel):
    job_id: Optional[str] = None
    job_title: str = Field(..., min_length=1)
    job_description: str = ""
    skills: str = ""
    responsibilities: str = ""
    title_level: str = "none"
    location: str = ""
    job_type: str = ""
    source: str = "user_input"
    algorithm: str = "Logistic Regression"


class BatchRequest(BaseModel):
    algorithm: str = "Logistic Regression"
    jobs: List[JobInput]


@app.on_event("startup")
def load_spark_and_models():
    """Initialize SparkSession and load pre-trained PySpark models once."""
    try:
        spark = (
            SparkSession.builder
            .appName("Job-Classification-Inference-Service")
            .master(os.getenv("SPARK_MASTER", "local[*]"))
            .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "2g"))
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("WARN")
        state["spark"] = spark

        labels_path = os.path.join(MODEL_DIR, "labels.json")
        pipeline_path = os.path.join(MODEL_DIR, "feature_pipeline")
        lr_path = os.path.join(MODEL_DIR, "lr_model")
        nb_path = os.path.join(MODEL_DIR, "nb_model")

        if not os.path.exists(labels_path) or not os.path.exists(pipeline_path):
            state["startup_error"] = (
                f"Saved PySpark models not found in '{MODEL_DIR}'. "
                "Run scripts/export_pyspark_models.py first."
            )
            logger.warning(state["startup_error"])
            return

        with open(labels_path, encoding="utf-8") as f:
            meta = json.load(f)
        state["labels"] = meta["labels"]
        state["version_tag"] = meta.get("version_tag", "v2.0-pyspark-l2")
        state["pipeline"] = PipelineModel.load(pipeline_path)

        if os.path.exists(lr_path):
            state["lr_model"] = LogisticRegressionModel.load(lr_path)
        if os.path.exists(nb_path):
            state["nb_model"] = NaiveBayesModel.load(nb_path)

        state["ready"] = True
        logger.info("PySpark models loaded successfully (%d labels).", len(state["labels"]))
    except Exception as exc:
        state["startup_error"] = str(exc)
        logger.exception("Failed to initialize PySpark inference service.")


@app.on_event("shutdown")
def stop_spark():
    if state["spark"] is not None:
        state["spark"].stop()


@app.get("/health")
def health():
    return {
        "status": "ready" if state["ready"] else "unavailable",
        "version_tag": state["version_tag"],
        "labels_count": len(state["labels"]),
        "models_loaded": {
            "logistic_regression": state["lr_model"] is not None,
            "naive_bayes": state["nb_model"] is not None,
        },
        "error": state["startup_error"],
    }


def _prepare_rows(jobs: List[JobInput]):
    rows = []
    for item in jobs:
        t_clean = clean_text_py(item.job_title)
        s_clean = clean_text_py(item.skills)
        r_clean = clean_text_py(item.responsibilities)
        d_clean = clean_text_py(item.job_description)
        m_text = " ".join(x for x in [t_clean, s_clean, r_clean, d_clean] if x).strip()
        rows.append({
            "job_id": item.job_id or str(uuid.uuid4()),
            "title_clean": t_clean,
            "skills_clean": s_clean,
            "resp_clean": r_clean,
            "desc_clean": d_clean,
            "model_text": m_text,
            "title_level": clean_text_py(item.title_level) or "none",
            "category_label": state["labels"][0] if state["labels"] else "Other",
        })
    return rows


def _run_inference(jobs: List[JobInput], algorithm: str):
    if not state["ready"]:
        raise HTTPException(status_code=503, detail=state["startup_error"] or "PySpark models not loaded.")

    use_nb = "naive bayes" in algorithm.lower()
    model = state["nb_model"] if use_nb else state["lr_model"]
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model '{algorithm}' is not loaded.")

    t0 = time.time()
    spark = state["spark"]
    rows = _prepare_rows(jobs)
    df = spark.createDataFrame(rows)
    df = add_boosted_text_columns(df)
    featured = state["pipeline"].transform(df)
    preds = model.transform(featured).select("job_id", "prediction", "probability").collect()

    labels = state["labels"]
    results = []
    for r in preds:
        pred_idx = int(r["prediction"])
        probs = r["probability"].toArray() if r["probability"] is not None else np.array([])
        conf = float(probs[pred_idx]) if len(probs) > pred_idx else None
        top2 = []
        if len(probs) >= 2:
            top2_idx = np.argsort(probs)[-2:][::-1]
            top2 = [{"category": labels[int(i)], "confidence": round(float(probs[int(i)]), 4)} for i in top2_idx]
        results.append({
            "job_id": r["job_id"],
            "predicted_category": labels[pred_idx] if pred_idx < len(labels) else "Other",
            "confidence": round(conf, 4) if conf is not None else None,
            "top2_predictions": top2,
            "algorithm": "Multinomial Naive Bayes" if use_nb else "Logistic Regression",
            "version_tag": state["version_tag"],
        })

    return {
        "status": "success",
        "count": len(results),
        "inference_time_sec": round(time.time() - t0, 3),
        "predictions": results,
    }


@app.post("/predict")
def predict_single(job: JobInput):
    res = _run_inference([job], job.algorithm)
    return {"status": "success", "prediction": res["predictions"][0], "inference_time_sec": res["inference_time_sec"]}


@app.post("/predict-batch")
def predict_batch(req: BatchRequest):
    if not req.jobs:
        raise HTTPException(status_code=400, detail="Batch job list cannot be empty.")
    return _run_inference(req.jobs, req.algorithm)
