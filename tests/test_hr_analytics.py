import unittest

import pandas as pd

from services.hr_analytics_service import (
    CsvJobRepository,
    HRAnalyticsService,
    JobFilter,
    _normalize_jobs_dataframe,
)


def _sample_jobs() -> pd.DataFrame:
    raw = pd.DataFrame(
        [
            {
                "job_id": "1",
                "job_title": "Backend Engineer Python",
                "company_name": "PT Tech",
                "location": "Jakarta Raya",
                "job_type": "full_time",
                "experience_level": "1-3",
                "education_req": "bachelor",
                "salary_min": 8_000_000,
                "salary_max": 12_000_000,
                "has_salary": True,
                "posted_date": "2026-06-01",
                "category_label": "IT & Engineering",
                "is_multi_role": 0,
                "skills_clean": "python, sql, docker",
            },
            {
                "job_id": "2",
                "job_title": "Frontend React Developer",
                "company_name": "PT Web",
                "location": "Bandung, Jawa Barat",
                "job_type": "full_time",
                "experience_level": "1-3",
                "education_req": "bachelor",
                "salary_min": 6_000_000,
                "salary_max": 10_000_000,
                "has_salary": True,
                "posted_date": "2026-06-15",
                "category_label": "IT & Engineering",
                "is_multi_role": 0,
                "skills_clean": "react, javascript, css",
            },
            {
                "job_id": "3",
                "job_title": "Fullstack & UI Designer",
                "company_name": "PT Studio",
                "location": "Surabaya, Jawa Timur",
                "job_type": "contract",
                "experience_level": "0-1",
                "education_req": "diploma",
                "salary_min": 7_000_000,
                "salary_max": 9_000_000,
                "has_salary": True,
                "posted_date": "2026-07-01",
                "category_label": "IT & Engineering",
                "is_multi_role": 1,
                "skills_clean": "python, figma",
            },
            {
                "job_id": "4",
                "job_title": "Sales Executive",
                "company_name": "PT Niaga",
                "location": "Jakarta Raya",
                "job_type": "full_time",
                "experience_level": "0-1",
                "education_req": "high_school",
                "salary_min": 999_999_999,  # outlier > 500M should be ignored
                "salary_max": 999_999_999,
                "has_salary": True,
                "posted_date": "2026-07-05",
                "category_label": "Sales & Business",
                "is_multi_role": 0,
                "skills_clean": "negotiation, sales",
            },
        ]
    )
    return _normalize_jobs_dataframe(raw, "unit_test")


class TestHRAnalyticsService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = HRAnalyticsService(_sample_jobs())

    def test_kpis_and_outlier_filtering(self) -> None:
        kpis = self.svc.compute_kpis(self.svc.jobs_df)
        self.assertEqual(kpis.total_jobs, 4)
        self.assertEqual(kpis.valid_salary_count, 3)  # 4th row outlier excluded
        self.assertAlmostEqual(kpis.median_salary_mid, 8_000_000.0)
        self.assertEqual(kpis.top_category, "IT & Engineering")
        self.assertAlmostEqual(kpis.multi_role_pct, 25.0)
        self.assertIn("Junior (1-3 thn)", set(self.svc.jobs_df["experience_level"]))
        self.assertIn("Entry / Fresh Grad (0-1 thn)", set(self.svc.jobs_df["experience_level"]))

    def test_empty_filter_returns_zero_kpis(self) -> None:
        empty = self.svc.filter_jobs(JobFilter(categories=("NonExistent",)))
        kpis = self.svc.compute_kpis(empty)
        self.assertEqual(kpis.total_jobs, 0)
        self.assertEqual(kpis.median_salary_mid, 0.0)

    def test_salary_benchmark_respects_min_samples(self) -> None:
        bench = self.svc.compute_salary_benchmark(self.svc.jobs_df, "category", min_samples=3)
        self.assertEqual(len(bench), 1)
        self.assertEqual(bench.iloc[0]["category"], "IT & Engineering")
        self.assertEqual(bench.iloc[0]["n"], 3)

    def test_geo_and_skills_and_classifier(self) -> None:
        prov, region_df, matrix = self.svc.compute_geo_summary(self.svc.jobs_df)
        self.assertFalse(prov.empty)
        self.assertEqual(region_df.iloc[0]["region"], "Jawa")
        self.assertFalse(matrix.empty)

        jawa_only = self.svc.filter_jobs(JobFilter(regions=("Jawa",)))
        self.assertEqual(len(jawa_only), 4)

        geojson = CsvJobRepository.load_indonesia_geojson()
        self.assertGreater(len(geojson.get("features", [])), 0)

        skills = self.svc.compute_top_skills(self.svc.jobs_df, top_n=5)
        self.assertEqual(skills.iloc[0]["skill_name"], "python")

        pred = self.svc.classify_job_draft("Python Backend Developer", "sql docker")
        self.assertEqual(pred.top1_category, "IT & Engineering")
        self.assertGreater(pred.median_salary, 0)


if __name__ == "__main__":
    unittest.main()
