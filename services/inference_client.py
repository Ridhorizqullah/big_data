# -*- coding: utf-8 -*-
"""
HTTP client for communicating with the decoupled PySpark FastAPI Inference Service.
Reads PYSPARK_API_URL from environment variables or Streamlit secrets.
"""
import os
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv

load_dotenv()


def _get_api_url() -> str:
    val = os.getenv("PYSPARK_API_URL", "")
    if val:
        return val.rstrip("/")
    try:
        import streamlit as st
        if "PYSPARK_API_URL" in st.secrets:
            return str(st.secrets["PYSPARK_API_URL"]).rstrip("/")
    except Exception:
        pass
    return "http://localhost:8000"


class PySparkInferenceClient:
    """Client for PySpark /predict, /predict-batch, and /health endpoints."""

    def __init__(self, base_url: Optional[str] = None, timeout: int = 30):
        self.base_url = (base_url or _get_api_url()).rstrip("/")
        self.timeout = timeout

    def check_health(self) -> Tuple[bool, Dict[str, Any]]:
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=min(self.timeout, 2))
            if resp.status_code == 200:
                data = resp.json()
                return data.get("status") == "ready", data
            return False, {"error": f"HTTP {resp.status_code}: {resp.text}"}
        except requests.RequestException as exc:
            return False, {"error": f"PySpark API tidak terjangkau di {self.base_url}: {exc}"}

    def predict_single(self, payload: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        try:
            resp = requests.post(f"{self.base_url}/predict", json=payload, timeout=self.timeout)
            if resp.status_code == 200:
                return True, resp.json()
            return False, {"error": f"HTTP {resp.status_code}: {resp.text}"}
        except requests.RequestException as exc:
            return False, {"error": f"Gagal menghubungi PySpark API: {exc}"}

    def predict_batch(self, jobs: List[Dict[str, Any]], algorithm: str) -> Tuple[bool, Dict[str, Any]]:
        try:
            resp = requests.post(
                f"{self.base_url}/predict-batch",
                json={"algorithm": algorithm, "jobs": jobs},
                timeout=max(self.timeout, 120),
            )
            if resp.status_code == 200:
                return True, resp.json()
            return False, {"error": f"HTTP {resp.status_code}: {resp.text}"}
        except requests.RequestException as exc:
            return False, {"error": f"Gagal menghubungi PySpark API untuk batch: {exc}"}
