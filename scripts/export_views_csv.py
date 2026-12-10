# -*- coding: utf-8 -*-
"""Export semua SQL view vw_* Supabase ke CSV untuk Tableau (Public)."""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from services.supabase_client import SupabaseService

VIEWS = [
    "vw_job_category_distribution",
    "vw_job_location_distribution",
    "vw_top_skills",
    "vw_model_performance",
    "vw_prediction_summary",
    "vw_prediction_trends",
]


def fetch_all(client, view, page_size=1000):
    rows, start = [], 0
    while True:
        res = client.table(view).select("*").range(start, start + page_size - 1).execute()
        rows.extend(res.data)
        if len(res.data) < page_size:
            return rows
        start += page_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tableau_exports")
    args = ap.parse_args()
    svc = SupabaseService(use_service_role=True)
    ok, msg = svc.test_connection()
    if not ok:
        sys.exit(f"[ERROR] {msg}")
    os.makedirs(args.out, exist_ok=True)
    for v in VIEWS:
        df = pd.DataFrame(fetch_all(svc.client, v))
        path = os.path.join(args.out, f"{v}.csv")
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"{v}: {len(df)} baris -> {path}")


if __name__ == "__main__":
    main()
