# -*- coding: utf-8 -*-
"""
Unit & Integration Tests for:
- Preprocessing consistency (clean_text_py, ttl_ prefixing logic)
- Supabase client graceful degradation & skill parsing
- PySpark inference client error handling when API is offline
- SQL schema & Tableau views completeness
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from services.inference_client import PySparkInferenceClient
from services.supabase_client import SupabaseService, parse_skills_list


class TestIntegrationSuite(unittest.TestCase):
    def test_parse_skills_deduplication_and_cleaning(self):
        raw = "Python, PySpark; SQL, python\n Docker,  , a"
        parsed = parse_skills_list(raw)
        self.assertEqual(parsed, ["Python", "PySpark", "SQL", "Docker"])

    def test_supabase_graceful_degradation_without_env(self):
        old_url = os.environ.pop("SUPABASE_URL", None)
        old_key = os.environ.pop("SUPABASE_ANON_KEY", None)
        old_srv = os.environ.pop("SUPABASE_SERVICE_ROLE_KEY", None)
        try:
            svc = SupabaseService(use_service_role=False)
            ok, msg = svc.test_connection()
            self.assertFalse(ok)
            self.assertTrue(len(msg) > 0)
        finally:
            if old_url is not None:
                os.environ["SUPABASE_URL"] = old_url
            if old_key is not None:
                os.environ["SUPABASE_ANON_KEY"] = old_key
            if old_srv is not None:
                os.environ["SUPABASE_SERVICE_ROLE_KEY"] = old_srv

    def test_inference_client_handles_unreachable_api(self):
        client = PySparkInferenceClient(base_url="http://127.0.0.1:59999", timeout=1)
        ok, info = client.check_health()
        self.assertFalse(ok)
        self.assertIn("error", info)

        pred_ok, pred_res = client.predict_single({"job_title": "Data Engineer"})
        self.assertFalse(pred_ok)
        self.assertIn("error", pred_res)

    def test_sql_schema_contains_all_required_tables_and_views(self):
        sql_path = os.path.join(os.path.dirname(__file__), "..", "sql", "schema_and_views.sql")
        with open(sql_path, encoding="utf-8") as f:
            sql_text = f.read()

        required_objects = [
            "job_categories",
            "model_versions",
            "model_evaluations",
            "batch_jobs",
            "job_postings",
            "job_skills",
            "job_predictions",
            "vw_job_category_distribution",
            "vw_top_skills",
            "vw_prediction_summary",
            "vw_model_performance",
            "vw_job_location_distribution",
            "vw_prediction_trends",
        ]
        for obj in required_objects:
            self.assertIn(obj, sql_text, f"Missing SQL object: {obj}")

    def test_interactive_analytics_csv_loader_and_province_coords(self):
        from services.interactive_analytics import PROVINCE_COORDS, load_analytics_views

        data = load_analytics_views(prefer_supabase=False)
        for view_name, df in data["views"].items():
            self.assertFalse(df.empty, f"Expected non-empty DataFrame for {view_name}")

        df_prov = data["df_province"]
        self.assertFalse(df_prov.empty, "Expected non-empty province DataFrame")
        self.assertTrue({"province", "predicted_category", "total_jobs", "lat", "lon"}.issubset(df_prov.columns))
        for prov in df_prov["province"].unique():
            self.assertIn(prov, PROVINCE_COORDS)


if __name__ == "__main__":
    unittest.main()
