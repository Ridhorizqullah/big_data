# -*- coding: utf-8 -*-
"""
Idempotent seeder to populate Supabase PostgreSQL with:
1. 13 job_categories (alphabetical model_label_index 0..12)
2. model_versions & model_evaluations from output_job_classification/metrics_summary.csv & classification_report.csv
3. Sample or full test-set job_postings, job_skills, and job_predictions
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from services.supabase_client import SupabaseService, parse_skills_list

CATEGORIES = [
    "Admin & HR", "Customer Service", "Design & Media", "Education",
    "Finance & Accounting", "Healthcare", "Hospitality & F&B", "IT & Engineering",
    "Manufacturing", "Marketing", "Operations & Logistics", "Other", "Sales & Business"
]


def seed_skills(client, args):
    if not args.skills_csv:
        return
    print("4. Seeding job_skills dari", args.skills_csv)
    existing = set()
    page = 0
    while True:
        res = client.table("job_postings").select("job_id").range(page * 1000, page * 1000 + 999).execute()
        existing.update(r["job_id"] for r in res.data)
        if len(res.data) < 1000:
            break
        page += 1
    df = pd.read_csv(args.skills_csv, usecols=["job_id", "job_requirements"], low_memory=False)
    df = df[df["job_id"].astype(str).isin(existing)]
    rows = []
    for _, r in df.iterrows():
        if pd.isna(r["job_requirements"]):
            continue
        for s in parse_skills_list(r["job_requirements"]):
            rows.append({"job_id": str(r["job_id"]), "skill_name": s})
    seen, uniq = set(), []
    for row in rows:
        k = (row["job_id"], row["skill_name"].lower())
        if k not in seen:
            seen.add(k)
            uniq.append(row)
    for i in range(0, len(uniq), 500):
        client.table("job_skills").upsert(uniq[i:i + 500], on_conflict="job_id,skill_name").execute()
    print(f"   {len(uniq)} skill rows untuk {df['job_id'].nunique()} lowongan.")


def main():
    parser = argparse.ArgumentParser(description="Seed Supabase tables from pipeline artifacts.")
    parser.add_argument("--artifacts", default="output_job_classification", help="Directory containing CSV artifacts")
    parser.add_argument("--max-rows", type=int, default=500, help="Max test prediction rows to seed (0 for all)")
    parser.add_argument("--skills-csv", default=None, help="CSV with job_id & job_requirements (e.g. merged_jobs_clean_v2.csv) to seed job_skills")
    parser.add_argument("--reset", action="store_true", help="Hapus job_predictions, job_postings (+skills) & model_evaluations sebelum seed")
    parser.add_argument("--skills-only", action="store_true", help="Only seed job_skills (skip categories/metrics/predictions)")
    args = parser.parse_args()

    svc = SupabaseService(use_service_role=True)
    ok, msg = svc.test_connection()
    if not ok:
        print(f"[ERROR] {msg}")
        sys.exit(1)

    client = svc.client
    if args.skills_only:
        seed_skills(client, args)
        return
    if args.reset:
        print("0. Reset tabel data...")
        client.table("job_predictions").delete().neq("job_id", "").execute()
        client.table("job_postings").delete().neq("job_id", "").execute()
        client.table("model_evaluations").delete().neq("version_id", 0).execute()
    print("1. Seeding job_categories (13 categories)...")
    cat_rows = [
        {"category_name": name, "model_label_index": idx, "description": f"Kategori lowongan {name}"}
        for idx, name in enumerate(CATEGORIES)
    ]
    client.table("job_categories").upsert(cat_rows, on_conflict="category_name").execute()
    cat_map = svc.get_category_map()

    metrics_path = os.path.join(args.artifacts, "metrics_summary.csv")
    report_path = os.path.join(args.artifacts, "classification_report.csv")
    preds_path = os.path.join(args.artifacts, "predictions_output.csv")

    version_id_lr = None
    if os.path.exists(metrics_path):
        print("2. Seeding model_versions & model_evaluations...")
        df_m = pd.read_csv(metrics_path)
        rep_json = pd.read_csv(report_path).to_dict(orient="records") if os.path.exists(report_path) else []

        for _, row in df_m.iterrows():
            algo_raw = str(row["Model"])
            algo = "Multinomial Naive Bayes" if "naive bayes" in algo_raw.lower() else "Logistic Regression"
            is_primary = algo == "Logistic Regression"

            ver_res = client.table("model_versions").upsert({
                "version_tag": "v2.0-pyspark-l2",
                "algorithm": algo,
                "is_primary": is_primary,
                "hyperparameters": {"regParam": 0.008, "maxIter": 150} if is_primary else {"smoothing": 0.25},
                "artifact_path": "saved_models/v2/" + ("lr_model" if is_primary else "nb_model"),
            }, on_conflict="version_tag,algorithm").execute()

            vid = ver_res.data[0]["version_id"]
            if is_primary:
                version_id_lr = vid

            client.table("model_evaluations").insert({
                "version_id": vid,
                "dataset_split": "test",
                "accuracy": float(row.get("Top-1 Accuracy", row.get("Accuracy", 0.0))),
                "top2_accuracy": float(row["Top-2 Accuracy"]) if "Top-2 Accuracy" in row else None,
                "weighted_precision": float(row["Weighted Precision"]),
                "weighted_recall": float(row["Weighted Recall"]),
                "weighted_f1": float(row["Weighted F1-Score"]),
                "training_time_sec": float(row["Training Time (s)"]),
                "inference_time_sec": float(row["Inference Time (s)"]),
                "per_class_report": rep_json if is_primary else None,
            }).execute()

    if os.path.exists(preds_path):
        df_p = pd.read_csv(preds_path, low_memory=False)
        if args.max_rows > 0:
            df_p = df_p.sample(n=min(args.max_rows, len(df_p)), random_state=42).reset_index(drop=True)
        print(f"3. Seeding {len(df_p)} job_postings & job_predictions...")

        chunk_size = 200
        for start in range(0, len(df_p), chunk_size):
            chunk = df_p.iloc[start:start + chunk_size]
            postings = []
            preds = []
            for _, r in chunk.iterrows():
                jid = str(r["job_id"])
                act_id = cat_map.get(str(r["category_label"]).strip())
                prd_id = cat_map.get(str(r["predicted_category"]).strip())
                if prd_id is None:
                    continue
                postings.append({
                    "job_id": jid,
                    "job_title": str(r["job_title"]),
                    "location": None if pd.isna(r.get("location")) else str(r["location"]),
                    "job_type": None if pd.isna(r.get("job_type")) else str(r["job_type"]),
                    "salary_min": None if pd.isna(r.get("salary_min")) else float(r["salary_min"]),
                    "salary_max": None if pd.isna(r.get("salary_max")) else float(r["salary_max"]),
                    "source": str(r.get("source", "dataset")),
                    "actual_category_id": act_id,
                    "is_multi_role": int(r.get("is_multi_role", 0)),
                    "label_confidence": None if pd.isna(r.get("label_confidence")) else float(r["label_confidence"]),
                })
                preds.append({
                    "job_id": jid,
                    "predicted_category_id": prd_id,
                    "confidence": None if pd.isna(r.get("label_confidence")) else float(r["label_confidence"]),
                    "algorithm": "Logistic Regression",
                    "version_id": version_id_lr,
                    "is_correct": bool(r["is_correct"]) if "is_correct" in r else None,
                })
            if postings:
                client.table("job_postings").upsert(postings, on_conflict="job_id").execute()
            if preds:
                client.table("job_predictions").insert(preds).execute()

    seed_skills(client, args)
    print("Seeding selesai!")


if __name__ == "__main__":
    main()
