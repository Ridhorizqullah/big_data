# -*- coding: utf-8 -*-
"""
Supabase PostgreSQL / PostgREST client wrapper for the Job Classification system.
Reads credentials exclusively from environment variables or Streamlit secrets.
"""
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()

try:
    from supabase import Client, create_client
except ImportError:
    Client = Any
    create_client = None


def _get_secret(key: str, default: str = "") -> str:
    val = os.getenv(key, "")
    if val:
        return val
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


def parse_skills_list(skills_raw: str) -> List[str]:
    """Split comma/semicolon-separated skills into deduplicated normalized skill names."""
    if not skills_raw:
        return []
    parts = re.split(r"[,;\n]+", str(skills_raw))
    seen = set()
    cleaned = []
    for p in parts:
        item = re.sub(r"\s+", " ", p.strip())
        if len(item) >= 2:
            key = item.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(item[:120])
    return cleaned


class SupabaseService:
    """Thread-safe wrapper around Supabase PostgREST API with graceful degradation."""

    def __init__(self, use_service_role: bool = True):
        self.url = _get_secret("SUPABASE_URL")
        self.key = (
            _get_secret("SUPABASE_SERVICE_ROLE_KEY")
            if use_service_role
            else _get_secret("SUPABASE_ANON_KEY")
        ) or _get_secret("SUPABASE_ANON_KEY")
        self.client: Optional[Client] = None
        self.error: Optional[str] = None

        if create_client is None:
            self.error = "Package 'supabase' belum terpasang. Jalankan: pip install supabase"
            return
        if not self.url or not self.key:
            self.error = "SUPABASE_URL atau SUPABASE_KEY belum dikonfigurasi di environment / secrets."
            return
        try:
            self.client = create_client(self.url, self.key)
        except Exception as exc:
            self.error = f"Gagal inisialisasi Supabase client: {exc}"

    @property
    def is_connected(self) -> bool:
        return self.client is not None

    def test_connection(self) -> Tuple[bool, str]:
        if not self.is_connected:
            return False, self.error or "Not configured"
        try:
            self.client.table("job_categories").select("category_id").limit(1).execute()
            return True, "Terhubung ke Supabase PostgreSQL"
        except Exception as exc:
            return False, f"Koneksi Supabase gagal: {exc}"

    def get_category_map(self) -> Dict[str, int]:
        if not self.is_connected:
            return {}
        res = self.client.table("job_categories").select("category_id, category_name").execute()
        return {r["category_name"]: r["category_id"] for r in (res.data or [])}

    def get_version_id(self, algorithm: str) -> Optional[int]:
        if not self.is_connected:
            return None
        res = (
            self.client.table("model_versions")
            .select("version_id")
            .eq("algorithm", algorithm)
            .order("trained_at", desc=True)
            .limit(1)
            .execute()
        )
        if res.data:
            return res.data[0]["version_id"]
        return None

    def save_prediction_record(
        self,
        job_data: Dict[str, Any],
        prediction_data: Dict[str, Any],
        batch_id: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Persist a single job posting, normalized skills, and prediction to Supabase."""
        if not self.is_connected:
            return False, self.error or "Supabase tidak terhubung."

        try:
            cat_map = self.get_category_map()
            pred_cat_name = prediction_data["predicted_category"]
            pred_cat_id = cat_map.get(pred_cat_name)
            if pred_cat_id is None:
                return False, f"Kategori '{pred_cat_name}' belum terdaftar di tabel job_categories."

            actual_cat_name = job_data.get("actual_category")
            actual_cat_id = cat_map.get(actual_cat_name) if actual_cat_name else None
            is_correct = (pred_cat_name == actual_cat_name) if actual_cat_name else None

            job_id = str(job_data["job_id"])
            posting_row = {
                "job_id": job_id,
                "job_title": job_data["job_title"],
                "job_description": job_data.get("job_description", ""),
                "skills_raw": job_data.get("skills", ""),
                "location": job_data.get("location") or None,
                "job_type": job_data.get("job_type") or None,
                "salary_min": job_data.get("salary_min"),
                "salary_max": job_data.get("salary_max"),
                "source": job_data.get("source", "user_input"),
                "actual_category_id": actual_cat_id,
                "is_multi_role": int(job_data.get("is_multi_role", 0)),
                "label_confidence": job_data.get("label_confidence"),
                "batch_id": batch_id,
            }
            self.client.table("job_postings").upsert(posting_row, on_conflict="job_id").execute()

            skills = parse_skills_list(job_data.get("skills", ""))
            if skills:
                skill_rows = [{"job_id": job_id, "skill_name": s} for s in skills]
                self.client.table("job_skills").upsert(skill_rows, on_conflict="job_id,skill_name").execute()

            version_id = self.get_version_id(prediction_data["algorithm"])
            pred_row = {
                "job_id": job_id,
                "predicted_category_id": pred_cat_id,
                "confidence": prediction_data.get("confidence"),
                "algorithm": prediction_data["algorithm"],
                "version_id": version_id,
                "is_correct": is_correct,
            }
            self.client.table("job_predictions").insert(pred_row).execute()
            return True, "Berhasil disimpan ke Supabase"
        except Exception as exc:
            return False, f"Gagal menyimpan ke Supabase: {exc}"

    def create_batch_job(self, file_name: str, total_rows: int, algorithm: str) -> Optional[str]:
        if not self.is_connected:
            return None
        res = (
            self.client.table("batch_jobs")
            .insert({
                "file_name": file_name,
                "total_rows": total_rows,
                "processed_rows": 0,
                "status": "processing",
                "algorithm_used": algorithm,
            })
            .execute()
        )
        return res.data[0]["batch_id"] if res.data else None

    def complete_batch_job(self, batch_id: str, processed_rows: int, status: str = "completed", error_message: Optional[str] = None):
        if not self.is_connected or not batch_id:
            return
        self.client.table("batch_jobs").update({
            "processed_rows": processed_rows,
            "status": status,
            "error_message": error_message,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }).eq("batch_id", batch_id).execute()

    def fetch_prediction_history(
        self,
        category: Optional[str] = None,
        date_start: Optional[str] = None,
        date_end: Optional[str] = None,
        search_query: Optional[str] = None,
        limit: int = 500,
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        if not self.is_connected:
            return [], self.error
        try:
            query = (
                self.client.table("vw_prediction_summary")
                .select("*")
                .order("predicted_at", desc=True)
                .limit(limit)
            )
            if category and category != "All":
                query = query.eq("predicted_category", category)
            if date_start:
                query = query.gte("predicted_at", f"{date_start}T00:00:00Z")
            if date_end:
                query = query.lte("predicted_at", f"{date_end}T23:59:59Z")
            if search_query:
                query = query.ilike("job_title", f"%{search_query}%")

            res = query.execute()
            return res.data or [], None
        except Exception as exc:
            return [], f"Gagal mengambil riwayat prediksi: {exc}"

    def fetch_model_evaluations(self) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        if not self.is_connected:
            return [], self.error
        try:
            res = (
                self.client.table("vw_model_performance")
                .select("*")
                .order("evaluated_at", desc=True)
                .execute()
            )
            return res.data or [], None
        except Exception as exc:
            return [], f"Gagal mengambil evaluasi model: {exc}"

    def fetch_view_all(
        self,
        view_name: str,
        page_size: int = 1000,
        max_pages: int = 25,
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """Fetch all rows from a Supabase table or SQL view using pagination."""
        if not self.is_connected:
            return [], self.error
        rows: List[Dict[str, Any]] = []
        try:
            for page in range(max_pages):
                start = page * page_size
                res = (
                    self.client.table(view_name)
                    .select("*")
                    .range(start, start + page_size - 1)
                    .execute()
                )
                batch = res.data or []
                rows.extend(batch)
                if len(batch) < page_size:
                    break
            return rows, None
        except Exception as exc:
            return [], f"Gagal memuat view {view_name}: {exc}"
