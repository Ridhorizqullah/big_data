# -*- coding: utf-8 -*-
"""
Modular Streamlit pages for:
1. Single Job Classification (PySpark API + Supabase)
2. Batch Classification via CSV Upload (PySpark API + Supabase batch_jobs)
3. Prediction History (Supabase PostgreSQL)
4. Tableau Analytics (4 Dashboards Embed + SQL Views Mapping)
"""
import os
import uuid
from datetime import date, timedelta
from typing import List

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from services.inference_client import PySparkInferenceClient
from services.supabase_client import SupabaseService, _get_secret


def render_single_classification_page(categories: List[str]):
    st.markdown("## 🎯 Klasifikasi Satu Lowongan Kerja (Real-Time PySpark)")
    st.markdown(
        "Masukkan detail lowongan pekerjaan untuk diprediksi menggunakan model **PySpark MLlib** "
        "yang telah dilatih dan disimpan (`PipelineModel`). Hasil prediksi otomatis disimpan ke **Supabase PostgreSQL**."
    )

    api_client = PySparkInferenceClient()
    supa = SupabaseService(use_service_role=True)
    api_ok, api_info = api_client.check_health()

    if not api_ok:
        st.warning(
            f"⚠️ **PySpark Inference Service belum aktif** ({api_info.get('error', 'unavailable')}). "
            "Jalankan `uvicorn main:app --port 8000` di folder `inference_service/` setelah mengekspor model dengan `scripts/export_pyspark_models.py`."
        )

    with st.form("single_job_form"):
        col1, col2 = st.columns(2)
        with col1:
            job_title = st.text_input("Judul Lowongan (Wajib)*", placeholder="Contoh: Senior Backend Engineer Java")
            location = st.text_input("Lokasi", placeholder="Contoh: Jakarta Selatan")
            job_type = st.selectbox("Tipe Pekerjaan", ["full_time", "contract", "internship", "part_time", "freelance"])
        with col2:
            algorithm = st.selectbox("Algoritma Model", ["Logistic Regression", "Multinomial Naive Bayes"])
            title_level = st.selectbox("Level Senioritas", ["none", "intern", "entry", "mid", "senior", "lead", "manager"])
            skills = st.text_input("Skills (pisahkan dengan koma)", placeholder="Contoh: Python, PySpark, SQL, Docker")

        job_description = st.text_area("Deskripsi Pekerjaan", height=130, placeholder="Tuliskan deskripsi singkat pekerjaan...")
        responsibilities = st.text_area("Tanggung Jawab (Opsional)", height=90, placeholder="Tuliskan tanggung jawab utama...")
        save_to_db = st.checkbox("Simpan hasil prediksi ke Supabase", value=True)
        submitted = st.form_submit_button("🚀 Prediksi Kategori", use_container_width=True)

    if submitted:
        if not job_title.strip():
            st.error("Judul lowongan tidak boleh kosong.")
            return
        if not api_ok:
            st.error("Prediksi dibatalkan: Layanan PySpark Inference API tidak tersedia. Tidak ada prediksi palsu yang dibuat.")
            return

        job_id = f"ui_{uuid.uuid4().hex[:16]}"
        payload = {
            "job_id": job_id,
            "job_title": job_title.strip(),
            "job_description": job_description.strip(),
            "skills": skills.strip(),
            "responsibilities": responsibilities.strip(),
            "title_level": title_level,
            "location": location.strip(),
            "job_type": job_type,
            "source": "user_input",
            "algorithm": algorithm,
        }

        with st.spinner("Menjalankan inferensi di PySpark MLlib..."):
            ok, res = api_client.predict_single(payload)

        if not ok:
            st.error(f"Inferensi gagal: {res.get('error')}")
            return

        pred = res["prediction"]
        conf = pred.get("confidence")
        conf_str = f"{conf * 100:.2f}%" if conf is not None else "N/A"

        st.success(f"Inferensi selesai dalam {res.get('inference_time_sec', 0)} detik!")
        c1, c2, c3 = st.columns(3)
        c1.metric("Kategori Prediksi", pred["predicted_category"])
        c2.metric("Confidence Score", conf_str)
        c3.metric("Algoritma", pred["algorithm"])

        if pred.get("top2_predictions"):
            st.markdown("##### Top-2 Rekomendasi Kategori")
            st.dataframe(pd.DataFrame(pred["top2_predictions"]), use_container_width=True)

        if save_to_db:
            saved, msg = supa.save_prediction_record(payload, pred)
            if saved:
                st.info(f"💾 {msg} (ID: `{job_id}`)")
            else:
                st.warning(f"Prediksi berhasil, namun penyimpanan ke Supabase gagal: {msg}")


def render_batch_classification_page():
    st.markdown("## 📦 Batch Classification (Upload CSV)")
    st.markdown(
        "Unggah file CSV berisi banyak lowongan untuk diklasifikasikan secara batch oleh **PySpark Inference API** "
        "dan dicatat pada tabel `batch_jobs` di Supabase."
    )

    api_client = PySparkInferenceClient()
    supa = SupabaseService(use_service_role=True)
    api_ok, api_info = api_client.check_health()

    if not api_ok:
        st.warning(f"⚠️ **PySpark Inference Service belum aktif**: {api_info.get('error', 'unavailable')}")

    uploaded_file = st.file_uploader("Unggah Dataset Lowongan (.csv)", type=["csv"])
    algorithm = st.selectbox("Pilih Model Batch", ["Logistic Regression", "Multinomial Naive Bayes"], key="batch_algo")
    save_to_db = st.checkbox("Simpan hasil & riwayat batch ke Supabase", value=True, key="batch_save")

    if uploaded_file is not None:
        try:
            df_in = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Gagal membaca file CSV: {exc}")
            return

        if "job_title" not in df_in.columns:
            st.error("Validasi gagal: File CSV wajib memiliki kolom `job_title`.")
            return

        st.success(f"CSV valid: **{len(df_in):,}** baris terdeteksi.")
        st.dataframe(df_in.head(5), use_container_width=True)

        if st.button("⚡ Jalankan Batch Classification", use_container_width=True):
            if not api_ok:
                st.error("Batch dibatalkan: Layanan PySpark Inference API tidak aktif.")
                return

            batch_id = supa.create_batch_job(uploaded_file.name, len(df_in), algorithm) if (save_to_db and supa.is_connected) else None
            jobs_payload = []
            for idx, row in df_in.iterrows():
                jobs_payload.append({
                    "job_id": str(row["job_id"]) if "job_id" in df_in.columns and pd.notna(row["job_id"]) else f"batch_{uuid.uuid4().hex[:12]}_{idx}",
                    "job_title": str(row["job_title"]) if pd.notna(row["job_title"]) else "Untitled",
                    "job_description": str(row.get("job_description", "")) if pd.notna(row.get("job_description", "")) else "",
                    "skills": str(row.get("skills", row.get("skills_clean", ""))) if pd.notna(row.get("skills", row.get("skills_clean", ""))) else "",
                    "responsibilities": str(row.get("job_responsibilities", "")) if pd.notna(row.get("job_responsibilities", "")) else "",
                    "location": str(row.get("location", "")) if pd.notna(row.get("location", "")) else "",
                    "job_type": str(row.get("job_type", "")) if pd.notna(row.get("job_type", "")) else "",
                    "source": "batch_csv",
                    "algorithm": algorithm,
                })

            progress = st.progress(0)
            all_preds = []
            chunk_size = 250
            try:
                for start in range(0, len(jobs_payload), chunk_size):
                    chunk = jobs_payload[start:start + chunk_size]
                    ok, res = api_client.predict_batch(chunk, algorithm)
                    if not ok:
                        raise RuntimeError(res.get("error", "Unknown inference error"))
                    all_preds.extend(res["predictions"])
                    progress.progress(min(1.0, (start + len(chunk)) / len(jobs_payload)))

                df_res = df_in.copy()
                df_res["predicted_category"] = [p["predicted_category"] for p in all_preds]
                df_res["confidence"] = [p["confidence"] for p in all_preds]
                df_res["algorithm"] = algorithm

                if save_to_db and supa.is_connected:
                    saved_count = 0
                    for job_item, pred_item in zip(jobs_payload, all_preds):
                        ok_s, _ = supa.save_prediction_record(job_item, pred_item, batch_id=batch_id)
                        if ok_s:
                            saved_count += 1
                    supa.complete_batch_job(batch_id, saved_count, status="completed")
                    st.info(f"💾 {saved_count:,} hasil prediksi tersimpan ke Supabase (Batch ID: `{batch_id}`).")

                st.success(f"✅ Batch selesai! {len(df_res):,} lowongan berhasil diklasifikasikan.")
                st.dataframe(df_res.head(50), use_container_width=True)

                fig_batch = px.bar(
                    df_res["predicted_category"].value_counts().reset_index(),
                    x="count", y="predicted_category", orientation="h",
                    title="Distribusi Kategori Hasil Batch", template="plotly_dark"
                )
                st.plotly_chart(fig_batch, use_container_width=True)

                st.download_button(
                    "📥 Ekspor Hasil Batch (CSV)",
                    data=df_res.to_csv(index=False).encode("utf-8"),
                    file_name=f"batch_predictions_{uploaded_file.name}",
                    mime="text/csv",
                )
            except Exception as exc:
                if batch_id and supa.is_connected:
                    supa.complete_batch_job(batch_id, len(all_preds), status="failed", error_message=str(exc))
                st.error(f"Pemrosesan batch gagal: {exc}")


def render_prediction_history_page(categories: List[str]):
    st.markdown("## 📜 Riwayat Klasifikasi (Supabase PostgreSQL)")
    supa = SupabaseService(use_service_role=False)
    ok, msg = supa.test_connection()

    if not ok:
        st.warning(f"⚠️ **Supabase belum terhubung**: {msg}")
        st.info(
            "Konfigurasikan `SUPABASE_URL` dan `SUPABASE_ANON_KEY` di `.env` atau `.streamlit/secrets.toml`, "
            "lalu jalankan `sql/schema_and_views.sql` di Supabase SQL Editor."
        )
        return

    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.5])
    with c1:
        cat_filter = st.selectbox("Filter Kategori Prediksi", ["All"] + categories)
    with c2:
        date_start = st.date_input("Dari Tanggal", value=date.today() - timedelta(days=30))
    with c3:
        date_end = st.date_input("Sampai Tanggal", value=date.today())
    with c4:
        search_q = st.text_input("Cari Judul Lowongan", placeholder="Ketik kata kunci...")

    rows, err = supa.fetch_prediction_history(
        category=cat_filter,
        date_start=str(date_start),
        date_end=str(date_end),
        search_query=search_q.strip() or None,
        limit=500,
    )
    if err:
        st.error(err)
        return

    if not rows:
        st.info("Belum ada riwayat prediksi untuk filter yang dipilih.")
        return

    df_hist = pd.DataFrame(rows)
    st.metric("Total Riwayat Ditampilkan", f"{len(df_hist):,}")
    st.dataframe(df_hist, use_container_width=True, height=450)
    st.download_button(
        "📥 Download Riwayat (CSV)",
        data=df_hist.to_csv(index=False).encode("utf-8"),
        file_name="prediction_history_supabase.csv",
        mime="text/csv",
    )


def render_tableau_analytics_page():
    st.markdown("## 📉 Tableau Analytics Dashboards")
    st.markdown(
        "Integrasi 4 dashboard analitik interaktif Tableau yang terhubung langsung ke **SQL Views Supabase PostgreSQL**."
    )

    dashboards = {
        "Dashboard 1: Job Market Overview": {
            "env": "TABLEAU_DASHBOARD_MARKET_URL",
            "views": "`vw_job_category_distribution`, `vw_job_location_distribution`",
            "metrics": "Total lowongan, distribusi kategori, kategori terbanyak, dan sebaran lokasi.",
        },
        "Dashboard 2: Skills Analysis": {
            "env": "TABLEAU_DASHBOARD_SKILLS_URL",
            "views": "`vw_top_skills` (dari tabel ternormalisasi `job_skills`)",
            "metrics": "Top skills keseluruhan, skills per kategori, dan perbandingan keterampilan.",
        },
        "Dashboard 3: Model Performance": {
            "env": "TABLEAU_DASHBOARD_MODEL_URL",
            "views": "`vw_model_performance`",
            "metrics": "Accuracy, Precision, Recall, F1-score, Confusion Matrix, dan komparasi LR vs Naive Bayes.",
        },
        "Dashboard 4: Prediction Analytics": {
            "env": "TABLEAU_DASHBOARD_PREDICTION_URL",
            "views": "`vw_prediction_summary`, `vw_prediction_trends`",
            "metrics": "Total prediksi, distribusi hasil prediksi, riwayat klasifikasi, dan tren waktu.",
        },
    }

    selected_dash = st.radio("Pilih Dashboard Tableau:", list(dashboards.keys()), horizontal=True)
    info = dashboards[selected_dash]

    st.caption(f"**Sumber SQL Views:** {info['views']} | **Cakupan:** {info['metrics']}")

    configured_url = _get_secret(info["env"], "")
    custom_url = st.text_input(
        "URL Embed Tableau (Tableau Public / Tableau Cloud Share Link):",
        value=configured_url,
        placeholder="https://public.tableau.com/views/...",
    )

    if custom_url.strip():
        embed_url = custom_url.strip()
        if "public.tableau.com" in embed_url and ":showVizHome" not in embed_url:
            sep = "&" if "?" in embed_url else "?"
            embed_url = f"{embed_url}{sep}:showVizHome=no&:embed=true"

        components.iframe(embed_url, height=760, scrolling=True)
    else:
        st.info(
            f"URL embed untuk **{selected_dash}** belum dikonfigurasi (`{info['env']}`). "
            "Publikasikan workbook Tableau ke Tableau Public atau Tableau Cloud (dengan Connected Apps / autentikasi yang sesuai), "
            "lalu tempelkan URL embed di kolom di atas atau di `.streamlit/secrets.toml`."
        )
