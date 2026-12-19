"""HRD Job Market Analytics Service & Repository Seam.

Implements 3-tier separation:
1. Repository Seam (JobMarketRepository / CsvJobRepository) for data loading.
2. Deep Domain Service (HRAnalyticsService) for KPI, salary, geo, skill, and draft classification.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from services.analytics_engine import CATEGORIES, load_evaluation_artifacts
from services.geo_mapper import FALLBACK_LABEL, PROVINCE_COORDS, enrich_locations, get_region

logger = logging.getLogger(__name__)

# Columns needed from merged_jobs_clean_v2.csv (skips heavy full-text columns)
LIGHTWEIGHT_MERGED_COLS = [
    "job_id",
    "source",
    "job_title",
    "company_name",
    "location",
    "job_type",
    "experience_level",
    "education_req",
    "salary_min",
    "salary_max",
    "has_salary",
    "posted_date",
    "category_label",
    "is_multi_role",
    "skills_clean",
]


@dataclass(frozen=True)
class JobFilter:
    """Filter criteria from the dashboard sidebar."""

    categories: Tuple[str, ...] = ()
    regions: Tuple[str, ...] = ()
    provinces: Tuple[str, ...] = ()
    job_types: Tuple[str, ...] = ()
    experience_levels: Tuple[str, ...] = ()
    education_reqs: Tuple[str, ...] = ()
    date_range: Optional[Tuple[str, str]] = None


@dataclass(frozen=True)
class ExecutiveKPI:
    """Top-level HRD KPI metrics."""

    total_jobs: int
    valid_salary_count: int
    salary_transparency_pct: float
    median_salary_mid: float
    top_category: str
    top_category_pct: float
    multi_role_pct: float


@dataclass(frozen=True)
class DraftPrediction:
    """Category prediction and market benchmark for a drafted job post."""

    top1_category: str
    top1_prob: float
    top2_category: str
    top2_prob: float
    median_salary: float
    salary_samples: int
    top_skills: Tuple[str, ...]


class JobMarketRepository(Protocol):
    """Seam for loading job market data independent of storage backend."""

    def load_jobs(self) -> pd.DataFrame: ...
    def load_fallback_skills(self) -> pd.DataFrame: ...


class CsvJobRepository:
    """CSV-backed repository prioritizing full v2 dataset with cloud fallback."""

    def __init__(
        self,
        merged_path: str = os.path.join("data", "merged_jobs_clean_v2.csv"),
        predictions_path: str = os.path.join("output_job_classification", "predictions_output.csv"),
        skills_path: str = os.path.join("tableau_exports", "vw_top_skills.csv"),
    ) -> None:
        self.merged_path = merged_path
        self.predictions_path = predictions_path
        self.skills_path = skills_path

    def load_jobs(self) -> pd.DataFrame:
        if os.path.exists(self.merged_path):
            df = pd.read_csv(
                self.merged_path,
                usecols=lambda c: c in LIGHTWEIGHT_MERGED_COLS,
                low_memory=False,
            )
            source_kind = "merged_v2"
        elif os.path.exists(self.predictions_path):
            df = pd.read_csv(self.predictions_path, low_memory=False)
            source_kind = "predictions_output"
        else:
            _, pred_df, _ = load_evaluation_artifacts()
            df = pred_df.copy()
            source_kind = "fallback_synthetic"

        return _normalize_jobs_dataframe(df, source_kind)

    def load_fallback_skills(self) -> pd.DataFrame:
        if os.path.exists(self.skills_path):
            return pd.read_csv(self.skills_path)
        return pd.DataFrame(columns=["skill_name", "category_name", "job_count"])

    @staticmethod
    def load_indonesia_geojson(
        geojson_path: str = os.path.join("config", "indonesia_provinces.geojson"),
    ) -> dict:
        if os.path.exists(geojson_path):
            with open(geojson_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"type": "FeatureCollection", "features": []}


EXPERIENCE_LABELS: Dict[str, str] = {
    "0-1": "Entry / Fresh Grad (0-1 thn)",
    "1-3": "Junior (1-3 thn)",
    "3-5": "Mid-Level (3-5 thn)",
    "5+": "Senior (5+ thn)",
    "5-10": "Senior (5+ thn)",
    "10+": "Senior (5+ thn)",
    "unknown": "Tidak Dicantumkan",
}


def format_experience_level(val: object) -> str:
    raw = str(val).strip() if val is not None else ""
    return EXPERIENCE_LABELS.get(raw, "Tidak Dicantumkan" if not raw or raw.lower() == "nan" else raw)


def _normalize_jobs_dataframe(df: pd.DataFrame, source_kind: str) -> pd.DataFrame:
    """Normalize schema differences between full dataset and cloud fallback."""
    out = df.copy()
    out.attrs["source_kind"] = source_kind

    if "category" not in out.columns:
        if "category_label" in out.columns:
            out["category"] = out["category_label"].fillna("Other").astype(str)
        elif "predicted_category" in out.columns:
            out["category"] = out["predicted_category"].fillna("Other").astype(str)
        else:
            out["category"] = "Other"

    for col, default in [
        ("job_title", "-"),
        ("company_name", "-"),
        ("location", "Indonesia"),
        ("job_type", "unknown"),
        ("experience_level", "unknown"),
        ("education_req", "unknown"),
        ("skills_clean", ""),
    ]:
        if col not in out.columns:
            out[col] = default
        else:
            out[col] = out[col].fillna(default).astype(str)

    out["experience_level"] = out["experience_level"].map(format_experience_level)

    out["salary_min"] = pd.to_numeric(out.get("salary_min"), errors="coerce")
    out["salary_max"] = pd.to_numeric(out.get("salary_max"), errors="coerce")

    if "has_salary" in out.columns:
        out["has_salary"] = out["has_salary"].astype(str).str.lower().isin(["true", "1", "yes"])
    else:
        out["has_salary"] = out["salary_min"].gt(0) | out["salary_max"].gt(0)

    # Compute midpoint salary; guard against extreme scraping typos (> 500M IDR/month)
    s_min = out["salary_min"].where(out["salary_min"].between(100_000, 500_000_000))
    s_max = out["salary_max"].where(out["salary_max"].between(100_000, 500_000_000))
    out["salary_mid"] = np.where(
        s_min.notna() & s_max.notna(),
        (s_min + s_max) / 2.0,
        s_min.fillna(s_max),
    )
    out["has_valid_salary"] = out["has_salary"] & out["salary_mid"].notna() & (out["salary_mid"] > 0)

    if "is_multi_role" in out.columns:
        out["is_multi_role"] = pd.to_numeric(out["is_multi_role"], errors="coerce").fillna(0).astype(int)
    else:
        out["is_multi_role"] = 0

    if "posted_date" in out.columns:
        out["posted_date_dt"] = pd.to_datetime(out["posted_date"], errors="coerce")
    else:
        out["posted_date_dt"] = pd.NaT

    if "province" not in out.columns:
        out = enrich_locations(out, location_col="location")
    out["region"] = out["province"].map(get_region)

    return out


class HRAnalyticsService:
    """Deep module encapsulating all HRD analytics and draft classification."""

    def __init__(self, jobs_df: pd.DataFrame, fallback_skills_df: Optional[pd.DataFrame] = None) -> None:
        self.jobs_df = jobs_df
        self.fallback_skills_df = (
            fallback_skills_df
            if fallback_skills_df is not None
            else pd.DataFrame(columns=["skill_name", "category_name", "job_count"])
        )
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._classifier: Optional[MultinomialNB] = None

    def filter_jobs(self, filters: JobFilter) -> pd.DataFrame:
        df = self.jobs_df
        if df.empty:
            return df

        mask = pd.Series(True, index=df.index)
        if filters.categories:
            mask &= df["category"].isin(filters.categories)
        if filters.regions:
            mask &= df["region"].isin(filters.regions)
        if filters.provinces:
            mask &= df["province"].isin(filters.provinces)
        if filters.job_types:
            mask &= df["job_type"].isin(filters.job_types)
        if filters.experience_levels:
            mask &= df["experience_level"].isin(filters.experience_levels)
        if filters.education_reqs:
            mask &= df["education_req"].isin(filters.education_reqs)
        if filters.date_range and df["posted_date_dt"].notna().any():
            start_dt, end_dt = pd.to_datetime(filters.date_range[0]), pd.to_datetime(filters.date_range[1])
            mask &= df["posted_date_dt"].between(start_dt, end_dt)

        return df.loc[mask]

    def compute_kpis(self, df: pd.DataFrame) -> ExecutiveKPI:
        total = len(df)
        if total == 0:
            return ExecutiveKPI(0, 0, 0.0, 0.0, "-", 0.0, 0.0)

        sal_df = df.loc[df["has_valid_salary"], "salary_mid"]
        valid_sal_count = int(len(sal_df))
        sal_pct = (valid_sal_count / total) * 100.0
        med_sal = float(sal_df.median()) if valid_sal_count > 0 else 0.0

        cat_counts = df["category"].value_counts()
        top_cat = str(cat_counts.index[0]) if not cat_counts.empty else "-"
        top_cat_pct = (float(cat_counts.iloc[0]) / total) * 100.0 if not cat_counts.empty else 0.0
        multi_pct = (float((df["is_multi_role"] == 1).sum()) / total) * 100.0

        return ExecutiveKPI(
            total_jobs=total,
            valid_salary_count=valid_sal_count,
            salary_transparency_pct=sal_pct,
            median_salary_mid=med_sal,
            top_category=top_cat,
            top_category_pct=top_cat_pct,
            multi_role_pct=multi_pct,
        )

    def compute_category_distribution(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(columns=["category", "total_jobs", "pct"])
        counts = df["category"].value_counts().reset_index()
        counts.columns = ["category", "total_jobs"]
        counts["pct"] = (counts["total_jobs"] / len(df)) * 100.0
        return counts

    def compute_posting_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        valid = df.dropna(subset=["posted_date_dt"])
        if valid.empty:
            return pd.DataFrame(columns=["period", "total_jobs"])
        trend = (
            valid.assign(period=valid["posted_date_dt"].dt.to_period("M").dt.to_timestamp())
            .groupby("period", as_index=False)
            .size()
            .rename(columns={"size": "total_jobs"})
            .sort_values("period")
        )
        return trend

    def compute_salary_benchmark(self, df: pd.DataFrame, group_col: str, min_samples: int = 3) -> pd.DataFrame:
        valid = df.loc[df["has_valid_salary"]].copy()
        if valid.empty or group_col not in valid.columns:
            return pd.DataFrame(columns=[group_col, "n", "p25", "median", "p75"])

        agg = (
            valid.groupby(group_col)["salary_mid"]
            .agg(
                n="count",
                p25=lambda s: float(np.percentile(s, 25)),
                median="median",
                p75=lambda s: float(np.percentile(s, 75)),
            )
            .reset_index()
        )
        agg = agg[agg["n"] >= min_samples].sort_values("median", ascending=False)
        return agg

    def compute_salary_heatmap(self, df: pd.DataFrame) -> pd.DataFrame:
        valid = df.loc[df["has_valid_salary"]]
        if valid.empty:
            return pd.DataFrame()
        pivot = valid.pivot_table(
            index="category",
            columns="experience_level",
            values="salary_mid",
            aggfunc="median",
        )
        return pivot

    def compute_geo_summary(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        if df.empty:
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

        mapped = df[df["province"] != FALLBACK_LABEL]
        if mapped.empty:
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

        prov = (
            mapped.groupby(["province", "region"], as_index=False)
            .agg(
                total_jobs=("job_id", "count") if "job_id" in df.columns else ("category", "count"),
                median_salary=("salary_mid", lambda s: float(s.dropna().median()) if s.notna().any() else np.nan),
                top_category=("category", lambda s: s.mode().iloc[0] if not s.mode().empty else "-"),
            )
            .sort_values("total_jobs", ascending=False)
        )
        prov["lat"] = prov["province"].map(lambda p: PROVINCE_COORDS.get(p, (np.nan, np.nan))[0])
        prov["lon"] = prov["province"].map(lambda p: PROVINCE_COORDS.get(p, (np.nan, np.nan))[1])
        prov = prov.dropna(subset=["lat", "lon"])

        region_df = (
            mapped.groupby("region", as_index=False)
            .agg(
                total_jobs=("job_id", "count") if "job_id" in df.columns else ("category", "count"),
                median_salary=("salary_mid", lambda s: float(s.dropna().median()) if s.notna().any() else np.nan),
                top_category=("category", lambda s: s.mode().iloc[0] if not s.mode().empty else "-"),
            )
            .sort_values("total_jobs", ascending=False)
        )

        top_provs = prov.head(10)["province"].tolist()
        matrix = (
            mapped[mapped["province"].isin(top_provs)]
            .pivot_table(index="province", columns="category", values="job_title", aggfunc="count", fill_value=0)
        )
        return prov, region_df, matrix

    def compute_top_skills(self, df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
        # Prefer live extraction from skills_clean when available
        has_skills_col = "skills_clean" in df.columns and df["skills_clean"].str.strip().ne("").any()
        if has_skills_col:
            tokens = (
                df["skills_clean"]
                .str.split(r"[,;|]+")
                .explode()
                .str.strip()
                .str.lower()
            )
            tokens = tokens[tokens.str.len().between(2, 40)]
            if not tokens.empty:
                res = tokens.value_counts().head(top_n).reset_index()
                res.columns = ["skill_name", "job_count"]
                return res

        # Cloud fallback using pre-exported vw_top_skills.csv
        if not self.fallback_skills_df.empty:
            f_df = self.fallback_skills_df
            active_cats = df["category"].unique().tolist() if not df.empty else CATEGORIES
            f_df = f_df[f_df["category_name"].isin(active_cats)]
            res = (
                f_df.groupby("skill_name", as_index=False)["job_count"]
                .sum()
                .sort_values("job_count", ascending=False)
                .head(top_n)
            )
            return res

        return pd.DataFrame(columns=["skill_name", "job_count"])

    def compute_requirements_breakdown(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        if df.empty or col not in df.columns:
            return pd.DataFrame(columns=["category", col, "total_jobs"])
        return (
            df.groupby(["category", col], as_index=False)
            .size()
            .rename(columns={"size": "total_jobs"})
        )

    def compute_multi_role_titles(self, df: pd.DataFrame, top_n: int = 12) -> pd.DataFrame:
        multi = df[df["is_multi_role"] == 1]
        if multi.empty:
            return pd.DataFrame(columns=["job_title", "category", "total_jobs"])
        return (
            multi.groupby(["job_title", "category"], as_index=False)
            .size()
            .rename(columns={"size": "total_jobs"})
            .sort_values("total_jobs", ascending=False)
            .head(top_n)
        )

    def _ensure_classifier(self) -> None:
        if self._classifier is not None and self._vectorizer is not None:
            return
        train_df = self.jobs_df[["job_title", "skills_clean", "category"]].dropna()
        # Cap at 25k rows so in-memory fit stays under ~0.5s
        if len(train_df) > 25_000:
            train_df = train_df.sample(n=25_000, random_state=42)
        texts = (train_df["job_title"] + " " + train_df["skills_clean"]).str.strip()
        self._vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))
        X = self._vectorizer.fit_transform(texts)
        self._classifier = MultinomialNB(alpha=0.5)
        self._classifier.fit(X, train_df["category"])

    def classify_job_draft(self, title: str, description: str = "") -> DraftPrediction:
        text = f"{title} {description}".strip()
        if not text:
            raise ValueError("Judul atau deskripsi lowongan tidak boleh kosong.")

        self._ensure_classifier()
        assert self._vectorizer is not None and self._classifier is not None

        X = self._vectorizer.transform([text])
        probs = self._classifier.predict_proba(X)[0]
        classes = self._classifier.classes_
        order = np.argsort(probs)[::-1]

        top1_cat = str(classes[order[0]])
        top1_prob = float(probs[order[0]])
        top2_cat = str(classes[order[1]]) if len(order) > 1 else top1_cat
        top2_prob = float(probs[order[1]]) if len(order) > 1 else 0.0

        cat_df = self.jobs_df[self.jobs_df["category"] == top1_cat]
        sal_series = cat_df.loc[cat_df["has_valid_salary"], "salary_mid"]
        med_sal = float(sal_series.median()) if not sal_series.empty else 0.0
        top_skills_df = self.compute_top_skills(cat_df, top_n=6)
        skills = tuple(top_skills_df["skill_name"].tolist()) if not top_skills_df.empty else ()

        return DraftPrediction(
            top1_category=top1_cat,
            top1_prob=top1_prob,
            top2_category=top2_cat,
            top2_prob=top2_prob,
            median_salary=med_sal,
            salary_samples=int(len(sal_series)),
            top_skills=skills,
        )
