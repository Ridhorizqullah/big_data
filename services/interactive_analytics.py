# -*- coding: utf-8 -*-
"""Interactive Web Analytics Dashboards (Plotly + Supabase Live / CSV Fallback).

Replaces static Tableau PNG exports with 4 interactive, cross-filtered dashboards:
1. Job Market Overview & Indonesia Province Map
2. Skills Analysis (Bar + Interactive Treemap + Category Heatmap)
3. Model Performance (LR vs NB + 6-Run Pipeline + Per-Class Report)
4. Prediction Analytics (Accuracy True vs False + Trends + Searchable Audit Table)
"""
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from services.supabase_client import SupabaseService, _get_secret

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORTS_DIR = os.path.join(BASE_DIR, "tableau_exports")

PROVINCE_COORDS: Dict[str, Tuple[float, float]] = {
    "Aceh": (4.6951, 96.7494),
    "Sumatera Utara": (2.1154, 99.5451),
    "Sumatera Barat": (-0.7399, 100.8000),
    "Riau": (0.2933, 101.7068),
    "Kepulauan Riau": (1.0500, 104.3500),
    "Jambi": (-1.6101, 103.6131),
    "Sumatera Selatan": (-3.3194, 103.9144),
    "Bangka Belitung": (-2.7411, 106.4406),
    "Bengkulu": (-3.5778, 102.3464),
    "Lampung": (-4.5586, 105.4068),
    "Jakarta Raya": (-6.2088, 106.8456),
    "Banten": (-6.4058, 106.0640),
    "Jawa Barat": (-6.9175, 107.6191),
    "Jawa Tengah": (-7.1510, 110.1403),
    "DI Yogyakarta": (-7.7956, 110.3695),
    "Jawa Timur": (-7.5361, 112.2384),
    "Bali": (-8.4095, 115.1889),
    "Nusa Tenggara Barat": (-8.6529, 117.3616),
    "Nusa Tenggara Timur": (-8.6574, 121.0794),
    "Kalimantan Barat": (-0.2788, 111.4753),
    "Kalimantan Tengah": (-1.6815, 113.3824),
    "Kalimantan Selatan": (-3.0926, 115.2838),
    "Kalimantan Timur": (0.5387, 116.4194),
    "Kalimantan Utara": (3.0731, 116.0414),
    "Sulawesi Utara": (0.6247, 123.9750),
    "Gorontalo": (0.6999, 122.4467),
    "Sulawesi Tengah": (-1.4300, 121.4456),
    "Sulawesi Barat": (-2.8441, 119.2321),
    "Sulawesi Selatan": (-3.6688, 119.9741),
    "Sulawesi Tenggara": (-4.1449, 122.1746),
    "Maluku": (-3.2385, 130.1453),
    "Maluku Utara": (1.5710, 127.8088),
    "Papua": (-4.2699, 138.0804),
    "Papua Barat": (-1.3361, 133.1747),
}

try:
    from scripts.build_province_map import to_province as _map_to_province
except Exception:
    _PROVINCE_NAMES = sorted(PROVINCE_COORDS.keys(), key=len, reverse=True)

    def _map_to_province(loc: Any) -> Optional[str]:
        s = str(loc).lower()
        for p in _PROVINCE_NAMES:
            if re.search(r"\b" + re.escape(p.lower()) + r"\b", s):
                return p
        return None


def _kpi_card(title: str, value: str, subtitle: str) -> str:
    return (
        '<div class="metric-card">'
        f'<div class="metric-title">{title}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-subtitle">{subtitle}</div>'
        "</div>"
    )


def _apply_style_map(styler: Any, func: Any, subset: List[str]) -> Any:
    if hasattr(styler, "map"):
        return styler.map(func, subset=subset)
    return styler.applymap(func, subset=subset)


def _read_csv_if_exists(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_csv(path, low_memory=False)
    return pd.DataFrame()


def _normalize_bool_col(series: pd.Series) -> pd.Series:
    def _parse(val: Any) -> Any:
        if pd.isna(val):
            return None
        if isinstance(val, bool):
            return val
        s = str(val).strip().lower()
        if s in {"true", "1", "yes"}:
            return True
        if s in {"false", "0", "no"}:
            return False
        return None

    return series.map(_parse)


@st.cache_data(ttl=120, show_spinner=False)
def load_analytics_views(prefer_supabase: bool = True) -> Dict[str, Any]:
    """Load the 6 SQL views from Supabase (with pagination) or fallback to local CSV exports."""
    views = [
        "vw_job_category_distribution",
        "vw_job_location_distribution",
        "vw_top_skills",
        "vw_model_performance",
        "vw_prediction_summary",
        "vw_prediction_trends",
    ]
    frames: Dict[str, pd.DataFrame] = {}
    live_views = 0

    svc = SupabaseService(use_service_role=False) if prefer_supabase else None
    supa_ready = False
    if svc is not None and svc.is_connected:
        supa_ready, _ = svc.test_connection()

    for v in views:
        df = pd.DataFrame()
        if supa_ready and svc is not None:
            rows, err = svc.fetch_view_all(v, page_size=1000, max_pages=25)
            if not err and rows:
                df = pd.DataFrame(rows)
                live_views += 1
        if df.empty:
            df = _read_csv_if_exists(os.path.join(EXPORTS_DIR, f"{v}.csv"))
        frames[v] = df

    df_summary = frames["vw_prediction_summary"]
    if not df_summary.empty and "is_correct" in df_summary.columns:
        df_summary["is_correct"] = _normalize_bool_col(df_summary["is_correct"])

    # Build province-level dataset dynamically from prediction summary when available
    mapped_jobs = 0
    total_jobs = len(df_summary)
    if not df_summary.empty and "location" in df_summary.columns:
        tmp = df_summary.copy()
        tmp["province"] = tmp["location"].map(_map_to_province)
        ok_mask = tmp["province"].notna()
        mapped_jobs = int(ok_mask.sum())
        group_cols = ["province", "predicted_category"]
        if "source" in tmp.columns:
            group_cols.append("source")
        df_prov = tmp[ok_mask].groupby(group_cols).size().reset_index(name="total_jobs")
    else:
        df_prov = _read_csv_if_exists(os.path.join(EXPORTS_DIR, "job_province_distribution.csv"))
        if not df_prov.empty and "source" not in df_prov.columns:
            df_prov["source"] = "glints"
        mapped_jobs = int(df_prov["total_jobs"].sum()) if not df_prov.empty else 0
        total_jobs = mapped_jobs

    if not df_prov.empty:
        df_prov["lat"] = df_prov["province"].map(lambda p: PROVINCE_COORDS.get(p, (None, None))[0])
        df_prov["lon"] = df_prov["province"].map(lambda p: PROVINCE_COORDS.get(p, (None, None))[1])
        df_prov = df_prov.dropna(subset=["lat", "lon"]).reset_index(drop=True)

    # Supplemental evaluation artifacts
    df_class_report = _read_csv_if_exists(os.path.join(BASE_DIR, "output_job_classification", "classification_report.csv"))
    df_runs = _read_csv_if_exists(os.path.join(BASE_DIR, "artifacts_hdfs", "metrics.csv"))
    if df_runs.empty:
        df_runs = _read_csv_if_exists(os.path.join(BASE_DIR, "artifacts_v2", "metrics_v2.csv"))

    if live_views == len(views):
        source_label = "Supabase PostgreSQL (Live SQL Views)"
    elif live_views > 0:
        source_label = f"Campuran: {live_views}/{len(views)} View Supabase + CSV Lokal"
    else:
        source_label = "CSV Lokal (tableau_exports/)"

    return {
        "views": frames,
        "df_province": df_prov,
        "mapped_jobs": mapped_jobs,
        "total_jobs": total_jobs,
        "df_class_report": df_class_report,
        "df_runs": df_runs,
        "source_label": source_label,
        "live_views": live_views,
    }


def _render_market_tab(data: Dict[str, Any]) -> None:
    df_cat = data["views"]["vw_job_category_distribution"]
    df_loc = data["views"]["vw_job_location_distribution"]
    df_prov = data["df_province"]

    if df_cat.empty:
        st.warning("Data distribusi kategori (`vw_job_category_distribution`) tidak tersedia.")
        return

    all_cats = sorted(df_cat["predicted_category"].dropna().unique().tolist())
    all_sources = ["All"] + sorted(df_cat["source"].dropna().astype(str).unique().tolist())

    f1, f2, f3, f4 = st.columns([2.2, 1.0, 1.1, 1.0])
    with f1:
        sel_cats = st.multiselect("Filter Kategori Prediksi:", all_cats, default=all_cats, key="mkt_cats")
    with f2:
        sel_src = st.selectbox("Sumber Portal:", all_sources, key="mkt_src")
    with f3:
        map_style = st.selectbox(
            "Gaya Peta:",
            ["Carto Darkmatter", "OpenStreetMap", "Peta Vektor Offline"],
            key="mkt_map_style",
        )
    with f4:
        top_n_loc = st.slider("Top-N Lokasi Spesifik:", 5, 30, 15, key="mkt_top_loc")

    use_log_color = st.checkbox(
        "Gunakan skala warna logaritmik untuk peta (memperjelas kontras provinsi di luar Pulau Jawa)",
        value=True,
        key="mkt_log_color",
    )

    if not sel_cats:
        st.info("Pilih minimal satu kategori prediksi untuk menampilkan visualisasi.")
        return

    df_cat_f = df_cat[df_cat["predicted_category"].isin(sel_cats)].copy()
    if sel_src != "All":
        df_cat_f = df_cat_f[df_cat_f["source"].astype(str) == sel_src]

    df_loc_f = df_loc[df_loc["predicted_category"].isin(sel_cats)].copy() if not df_loc.empty else pd.DataFrame()
    df_prov_f = df_prov[df_prov["predicted_category"].isin(sel_cats)].copy() if not df_prov.empty else pd.DataFrame()
    if sel_src != "All" and not df_prov_f.empty and "source" in df_prov_f.columns:
        df_prov_f = df_prov_f[df_prov_f["source"].astype(str) == sel_src]

    total_jobs = int(df_cat_f["total_jobs"].sum()) if not df_cat_f.empty else 0
    cat_agg = (
        df_cat_f.groupby("predicted_category", as_index=False)["total_jobs"]
        .sum()
        .sort_values("total_jobs", ascending=False)
    )
    top_cat = cat_agg.iloc[0]["predicted_category"] if not cat_agg.empty else "-"
    top_cat_cnt = int(cat_agg.iloc[0]["total_jobs"]) if not cat_agg.empty else 0
    top_cat_pct = (top_cat_cnt / total_jobs * 100) if total_jobs > 0 else 0.0

    prov_totals = (
        df_prov_f.groupby("province", as_index=False)["total_jobs"]
        .sum()
        .sort_values("total_jobs", ascending=False)
        if not df_prov_f.empty
        else pd.DataFrame()
    )
    top_prov = prov_totals.iloc[0]["province"] if not prov_totals.empty else "-"
    top_prov_cnt = int(prov_totals.iloc[0]["total_jobs"]) if not prov_totals.empty else 0
    mapped_cnt = int(prov_totals["total_jobs"].sum()) if not prov_totals.empty else 0
    coverage_pct = (mapped_cnt / total_jobs * 100) if total_jobs > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(_kpi_card("Total Lowongan Terfilter", f"{total_jobs:,}", f"{len(sel_cats)} kategori aktif"), unsafe_allow_html=True)
    k2.markdown(_kpi_card("Kategori Terbanyak", top_cat, f"{top_cat_cnt:,} lowongan ({top_cat_pct:.1f}%)"), unsafe_allow_html=True)
    k3.markdown(_kpi_card("Provinsi Terpadat", top_prov, f"{top_prov_cnt:,} lowongan terpetakan"), unsafe_allow_html=True)
    k4.markdown(_kpi_card("Cakupan Peta Provinsi", f"{coverage_pct:.1f}%", f"{mapped_cnt:,} dari {total_jobs:,} lowongan"), unsafe_allow_html=True)

    st.info(
        f"Ringkasan HR: Permintaan tertinggi ada di kategori {top_cat} ({top_cat_pct:.1f}% dari {total_jobs:,} lowongan). "
        f"Sebaran terbanyak berada di {top_prov} ({top_prov_cnt:,} lowongan). "
        "Gunakan peta untuk melihat wilayah dengan persaingan rekrutmen tinggi atau wilayah alternatif di luar Jawa."
    )
    st.markdown("##### Sebaran lowongan kerja per provinsi")
    if not df_prov_f.empty:
        prov_cat_top = (
            df_prov_f.groupby(["province", "predicted_category"], as_index=False)["total_jobs"]
            .sum()
            .sort_values(["province", "total_jobs"], ascending=[True, False])
        )
        top_cats_map: Dict[str, str] = {}
        for prov, grp in prov_cat_top.groupby("province"):
            top3 = [f"{r['predicted_category']} ({int(r['total_jobs'])})" for _, r in grp.head(3).iterrows()]
            top_cats_map[str(prov)] = ", ".join(top3)

        prov_agg = (
            df_prov_f.groupby(["province", "lat", "lon"], as_index=False)["total_jobs"]
            .sum()
            .sort_values("total_jobs", ascending=False)
        )
        prov_agg["proporsi_pct"] = (prov_agg["total_jobs"] / max(mapped_cnt, 1) * 100).round(1)
        prov_agg["top_kategori"] = prov_agg["province"].map(lambda p: top_cats_map.get(str(p), "-"))
        prov_agg["color_val"] = np.log10(prov_agg["total_jobs"].clip(lower=1)) if use_log_color else prov_agg["total_jobs"]
        color_label = "Log10(Lowongan)" if use_log_color else "Jumlah Lowongan"

        if map_style == "Peta Vektor Offline":
            fig_map = px.scatter_geo(
                prov_agg,
                lat="lat",
                lon="lon",
                size="total_jobs",
                color="color_val",
                hover_name="province",
                hover_data={"total_jobs": ":,", "proporsi_pct": ":.1f", "top_kategori": True, "color_val": False, "lat": False, "lon": False},
                size_max=42,
                color_continuous_scale="YlGnBu",
                template="plotly_dark",
                labels={"total_jobs": "Total Lowongan", "proporsi_pct": "Porsi (%)", "top_kategori": "Top 3 Kategori", "color_val": color_label},
            )
            fig_map.update_geos(
                scope="asia",
                center={"lat": -2.3, "lon": 118.0},
                projection_scale=4.2,
                showcountries=True,
                countrycolor="#30363D",
                showland=True,
                landcolor="#161B22",
                showocean=True,
                oceancolor="#0D1117",
            )
        else:
            style_id = "carto-darkmatter" if map_style == "Carto Darkmatter" else "open-street-map"
            fig_map = px.scatter_map(
                prov_agg,
                lat="lat",
                lon="lon",
                size="total_jobs",
                color="color_val",
                hover_name="province",
                hover_data={"total_jobs": ":,", "proporsi_pct": ":.1f", "top_kategori": True, "color_val": False, "lat": False, "lon": False},
                size_max=44,
                zoom=3.9,
                center={"lat": -2.3, "lon": 118.0},
                map_style=style_id,
                color_continuous_scale="Tealgrn" if map_style == "Carto Darkmatter" else "YlGnBu",
                template="plotly_dark",
                labels={"total_jobs": "Total Lowongan", "proporsi_pct": "Porsi (%)", "top_kategori": "Top 3 Kategori", "color_val": color_label},
            )

        fig_map.update_layout(height=490, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_map, use_container_width=True)
        st.caption(
            f"Arahkan kursor ke titik provinsi untuk melihat detail jumlah & Top 3 kategori. "
            f"Cakupan pemetaan: **{mapped_cnt:,} dari {total_jobs:,} ({coverage_pct:.1f}%)** lowongan; "
            "lokasi ambigu/kecamatan tanpa nama kota/provinsi dikecualikan agar tidak salah peta."
        )
    else:
        st.info("Tidak ada data provinsi yang cocok dengan filter aktif.")

    st.markdown("---")
    c_left, c_right = st.columns([1.15, 1.0])
    with c_left:
        st.markdown("##### Distribusi lowongan per kategori")
        compare_mode = st.radio(
            "Tampilan Kategori:",
            ["Hasil Prediksi Model", "Bandingkan Prediksi vs Aktual"],
            horizontal=True,
            key="mkt_cmp_mode",
        )
        if compare_mode == "Hasil Prediksi Model":
            fig_cat = px.bar(
                cat_agg,
                x="total_jobs",
                y="predicted_category",
                orientation="h",
                text="total_jobs",
                color="total_jobs",
                color_continuous_scale="Blues",
                template="plotly_dark",
                labels={"predicted_category": "Kategori", "total_jobs": "Jumlah Lowongan"},
            )
            fig_cat.update_layout(yaxis=dict(autorange="reversed"), showlegend=False, coloraxis_showscale=False, height=430, margin=dict(l=10, r=20, t=10, b=20))
        else:
            act_agg = df_cat_f.groupby("actual_category", as_index=False)["total_jobs"].sum().rename(columns={"actual_category": "Kategori", "total_jobs": "Aktual"})
            prd_agg = cat_agg.rename(columns={"predicted_category": "Kategori", "total_jobs": "Prediksi"})
            merged = pd.merge(prd_agg, act_agg, on="Kategori", how="outer").fillna(0)
            melt = merged.melt(id_vars=["Kategori"], value_vars=["Prediksi", "Aktual"], var_name="Sumber Label", value_name="Jumlah")
            fig_cat = px.bar(
                melt,
                x="Jumlah",
                y="Kategori",
                color="Sumber Label",
                barmode="group",
                orientation="h",
                color_discrete_sequence=["#58A6FF", "#3FB950"],
                template="plotly_dark",
            )
            fig_cat.update_layout(yaxis=dict(autorange="reversed"), height=430, margin=dict(l=10, r=20, t=10, b=20), legend=dict(orientation="h", y=1.06))
        st.plotly_chart(fig_cat, use_container_width=True)

    with c_right:
        st.markdown(f"##### Top {top_n_loc} kota atau lokasi spesifik")
        if not df_loc_f.empty:
            loc_agg = (
                df_loc_f.groupby("location", as_index=False)["total_jobs"]
                .sum()
                .sort_values("total_jobs", ascending=False)
                .head(top_n_loc)
            )
            fig_loc = px.bar(
                loc_agg,
                x="total_jobs",
                y="location",
                orientation="h",
                text="total_jobs",
                color="total_jobs",
                color_continuous_scale="Teal",
                template="plotly_dark",
                labels={"location": "Lokasi", "total_jobs": "Jumlah Lowongan"},
            )
            fig_loc.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False, height=430, margin=dict(l=10, r=20, t=40, b=20))
            st.plotly_chart(fig_loc, use_container_width=True)
        else:
            st.info("Data lokasi spesifik tidak tersedia.")


def _render_skills_tab(data: Dict[str, Any]) -> None:
    df_skills = data["views"]["vw_top_skills"]
    if df_skills.empty:
        st.warning("Data keterampilan (`vw_top_skills`) masih kosong.")
        return

    all_cats = ["Semua Kategori"] + sorted(df_skills["category_name"].dropna().unique().tolist())
    s1, s2, s3 = st.columns([1.3, 1.0, 1.3])
    with s1:
        focus_cat = st.selectbox("Fokus Kategori Pekerjaan:", all_cats, key="sk_cat")
    with s2:
        top_n = st.slider("Jumlah Top Skills:", 10, 35, 20, key="sk_topn")
    with s3:
        search_skill = st.text_input("Cari Nama Skill:", placeholder="Contoh: Python, Excel, Sales...", key="sk_search")

    df_f = df_skills.copy()
    if focus_cat != "Semua Kategori":
        df_f = df_f[df_f["category_name"] == focus_cat]
    if search_skill.strip():
        df_f = df_f[df_f["skill_name"].astype(str).str.contains(search_skill.strip(), case=False, na=False)]

    if df_f.empty:
        st.info("Tidak ada skill yang cocok dengan filter tersebut.")
        return

    skill_totals = (
        df_f.groupby("skill_name", as_index=False)["job_count"]
        .sum()
        .sort_values("job_count", ascending=False)
    )
    top_skill_names = skill_totals.head(top_n)["skill_name"].tolist()
    df_top = df_f[df_f["skill_name"].isin(top_skill_names)].copy()
    cat_diversity = df_f.groupby("category_name")["skill_name"].nunique().sort_values(ascending=False)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(_kpi_card("Skill Unik Ditemukan", f"{df_f['skill_name'].nunique():,}", f"Filter: {focus_cat}"), unsafe_allow_html=True)
    k2.markdown(_kpi_card("Total Kemunculan Skill", f"{int(df_f['job_count'].sum()):,}", "Akumulasi tag lowongan"), unsafe_allow_html=True)
    k3.markdown(_kpi_card("Skill #1 Paling Dicari", str(skill_totals.iloc[0]["skill_name"]), f"{int(skill_totals.iloc[0]['job_count']):,} lowongan"), unsafe_allow_html=True)
    k4.markdown(_kpi_card("Kategori Paling Beragam", str(cat_diversity.index[0]), f"{int(cat_diversity.iloc[0])} skill unik"), unsafe_allow_html=True)

    top3_skills = ", ".join(
        f"{r['skill_name']} ({int(r['job_count'])})" for _, r in skill_totals.head(3).iterrows()
    )
    st.info(
        f"Rekomendasi kualifikasi HR ({focus_cat}): Tiga keterampilan paling sering diminta adalah {top3_skills}. "
        "Gunakan daftar ini sebagai acuan syarat wajib pada lowongan dan penyaringan kandidat."
    )
    st.markdown(f"##### Top {len(top_skill_names)} keterampilan paling dibutuhkan")
    fig_bar = px.bar(
        df_top,
        x="job_count",
        y="skill_name",
        color="category_name",
        orientation="h",
        category_orders={"skill_name": top_skill_names},
        template="plotly_dark",
        labels={"job_count": "Jumlah Lowongan", "skill_name": "Keterampilan", "category_name": "Kategori"},
    )
    fig_bar.update_layout(
        height=max(420, len(top_skill_names) * 24),
        margin=dict(l=10, r=20, t=20, b=20),
        legend=dict(title="Kategori", orientation="v", yanchor="top", y=1),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")
    sub_tree, sub_heat = st.tabs(["Treemap kategori ke skill", "Heatmap skill lintas kategori"])
    with sub_tree:
        df_tree = df_f.sort_values("job_count", ascending=False).head(80)
        fig_tree = px.treemap(
            df_tree,
            path=["category_name", "skill_name"],
            values="job_count",
            color="job_count",
            color_continuous_scale="Blues",
            template="plotly_dark",
            labels={"job_count": "Jumlah Lowongan"},
        )
        fig_tree.update_layout(height=480, margin=dict(l=10, r=10, t=25, b=10))
        st.plotly_chart(fig_tree, use_container_width=True)
        st.caption("Klik kotak kategori pada treemap untuk zoom-in ke daftar skill di dalamnya.")

    with sub_heat:
        top15 = skill_totals.head(15)["skill_name"].tolist()
        piv = (
            df_f[df_f["skill_name"].isin(top15)]
            .pivot_table(index="skill_name", columns="category_name", values="job_count", aggfunc="sum", fill_value=0)
            .reindex(index=top15)
        )
        fig_hm = px.imshow(
            piv,
            color_continuous_scale="Blues",
            aspect="auto",
            text_auto=True,
            template="plotly_dark",
            labels=dict(x="Kategori", y="Skill", color="Lowongan"),
        )
        fig_hm.update_layout(height=480, xaxis=dict(tickangle=35), margin=dict(l=10, r=10, t=20, b=40))
        st.plotly_chart(fig_hm, use_container_width=True)


def _render_model_tab(data: Dict[str, Any]) -> None:
    df_perf = data["views"]["vw_model_performance"]
    df_runs = data["df_runs"]
    df_rep = data["df_class_report"]

    if df_perf.empty:
        st.warning("Data evaluasi model (`vw_model_performance`) tidak tersedia.")
        return

    best_row = df_perf.sort_values("accuracy", ascending=False).iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(_kpi_card("Algoritma Terbaik", str(best_row["algorithm"]), f"Tag: {best_row.get('version_tag', 'v2')}"), unsafe_allow_html=True)
    k2.markdown(_kpi_card("Top-1 Accuracy", f"{float(best_row['accuracy']) * 100:.2f}%", "Akurasi prediksi utama"), unsafe_allow_html=True)
    top2_val = best_row.get("top2_accuracy")
    k3.markdown(
        _kpi_card("Top-2 Accuracy", f"{float(top2_val) * 100:.2f}%" if pd.notna(top2_val) else "N/A", "Rekomendasi 2 kategori"),
        unsafe_allow_html=True,
    )
    k4.markdown(_kpi_card("Weighted F1-Score", f"{float(best_row['weighted_f1']) * 100:.2f}%", "Metrik seleksi utama"), unsafe_allow_html=True)

    c1, c2 = st.columns([1.45, 1.0])
    with c1:
        st.markdown("##### Komparasi metrik evaluasi")
        metric_map = {
            "accuracy": "Accuracy",
            "top2_accuracy": "Top-2 Accuracy",
            "weighted_precision": "Weighted Precision",
            "weighted_recall": "Weighted Recall",
            "weighted_f1": "Weighted F1",
        }
        avail_cols = [c for c in metric_map if c in df_perf.columns and df_perf[c].notna().any()]
        df_m = df_perf.melt(id_vars=["algorithm"], value_vars=avail_cols, var_name="Metrik", value_name="Skor")
        df_m["Metrik"] = df_m["Metrik"].map(metric_map)

        fig_m = px.bar(
            df_m,
            x="Metrik",
            y="Skor",
            color="algorithm",
            barmode="group",
            text_auto=".2%",
            color_discrete_sequence=["#58A6FF", "#E3B341"],
            template="plotly_dark",
            labels={"algorithm": "Algoritma"},
        )
        fig_m.update_layout(
            yaxis=dict(range=[0.6, 1.0], tickformat=".0%", title="Skor (0 - 100%)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=400,
            margin=dict(l=10, r=10, t=30, b=20),
        )
        st.plotly_chart(fig_m, use_container_width=True)

    with c2:
        st.markdown("##### Waktu training dan inferensi (detik)")
        time_map = {"training_time_sec": "Training (s)", "inference_time_sec": "Inference (s)"}
        t_cols = [c for c in time_map if c in df_perf.columns and df_perf[c].notna().any()]
        if t_cols:
            df_t = df_perf.melt(id_vars=["algorithm"], value_vars=t_cols, var_name="Tahap", value_name="Detik")
            df_t["Tahap"] = df_t["Tahap"].map(time_map)
            fig_t = px.bar(
                df_t,
                x="Tahap",
                y="Detik",
                color="algorithm",
                barmode="group",
                text_auto=".2f",
                color_discrete_sequence=["#3FB950", "#F0883E"],
                template="plotly_dark",
                labels={"algorithm": "Algoritma"},
            )
            fig_t.update_layout(
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=400,
                margin=dict(l=10, r=10, t=30, b=20),
            )
            st.plotly_chart(fig_t, use_container_width=True)

    if not df_runs.empty and {"run_id", "accuracy", "f1_weighted"}.issubset(df_runs.columns):
        st.markdown("---")
        st.markdown("##### Eksperimen 6 kandidat pipeline PySpark")
        df_r = df_runs.copy()
        df_r["Status"] = df_r.get("selected", False).map(lambda x: "Winner (Terpilih)" if bool(x) else "Kandidat")
        fig_runs = px.bar(
            df_r.sort_values("f1_weighted", ascending=True),
            x="f1_weighted",
            y="run_id",
            color="Status",
            orientation="h",
            text_auto=".2%",
            hover_data=[c for c in ["accuracy", "f1_macro", "fit_seconds"] if c in df_r.columns],
            color_discrete_map={"Winner (Terpilih)": "#3FB950", "Kandidat": "#58A6FF"},
            template="plotly_dark",
            labels={"run_id": "Run ID (Fitur __ Algoritma)", "f1_weighted": "Weighted F1-Score"},
        )
        fig_runs.update_layout(xaxis=dict(range=[0.5, 0.9], tickformat=".0%"), height=320, margin=dict(l=10, r=20, t=20, b=20))
        st.plotly_chart(fig_runs, use_container_width=True)

    if not df_rep.empty and "F1-Score" in df_rep.columns:
        st.markdown("---")
        st.markdown("##### Performa model per kategori pekerjaan")
        r_left, r_right = st.columns([1.1, 1.0])
        with r_left:
            df_rep_sorted = df_rep.sort_values("F1-Score", ascending=True)
            fig_f1 = px.bar(
                df_rep_sorted,
                x="F1-Score",
                y="Kategori",
                orientation="h",
                text_auto=".1%",
                color="F1-Score",
                color_continuous_scale="RdYlGn",
                range_color=[0.4, 0.95],
                template="plotly_dark",
            )
            fig_f1.update_layout(xaxis=dict(tickformat=".0%"), coloraxis_showscale=False, height=430, margin=dict(l=10, r=20, t=10, b=20))
            st.plotly_chart(fig_f1, use_container_width=True)

        with r_right:
            def _tier_color(val: float) -> str:
                if val >= 0.80:
                    return "color: #7EE787; font-weight: bold;"
                if val >= 0.65:
                    return "color: #E3B341;"
                return "color: #F85149;"

            styled = _apply_style_map(
                df_rep.sort_values("F1-Score", ascending=False).style.format(
                    {"Precision": "{:.2%}", "Recall": "{:.2%}", "F1-Score": "{:.2%}", "Support": "{:,}"}
                ),
                _tier_color,
                subset=["F1-Score"],
            )
            st.dataframe(styled, use_container_width=True, height=430, hide_index=True)


def _render_prediction_tab(data: Dict[str, Any]) -> None:
    df_sum = data["views"]["vw_prediction_summary"]
    df_trends = data["views"]["vw_prediction_trends"]

    if df_sum.empty:
        st.warning("Data ringkasan prediksi (`vw_prediction_summary`) tidak tersedia.")
        return

    all_cats = sorted(df_sum["predicted_category"].dropna().unique().tolist())
    all_types = sorted(df_sum["job_type"].dropna().astype(str).unique().tolist()) if "job_type" in df_sum.columns else []

    p1, p2, p3, p4 = st.columns([2.0, 1.1, 1.1, 1.2])
    with p1:
        sel_cats = st.multiselect("Filter Kategori Prediksi:", all_cats, default=all_cats, key="prd_cats")
    with p2:
        status_opt = st.radio("Status Prediksi:", ["Semua", "Benar (True)", "Salah (False)"], key="prd_status")
    with p3:
        min_conf, max_conf = st.slider("Rentang Confidence:", 0.0, 1.0, (0.0, 1.0), 0.05, key="prd_conf")
    with p4:
        sel_types = st.multiselect("Tipe Pekerjaan:", all_types, default=all_types, key="prd_types") if all_types else []

    if not sel_cats:
        st.info("Pilih minimal satu kategori untuk melihat analitik prediksi.")
        return

    df_f = df_sum[df_sum["predicted_category"].isin(sel_cats)].copy()
    if "confidence" in df_f.columns:
        df_f = df_f[df_f["confidence"].fillna(0).between(min_conf, max_conf)]
    if sel_types and "job_type" in df_f.columns:
        df_f = df_f[df_f["job_type"].fillna("unknown").astype(str).isin(sel_types) | df_f["job_type"].isna()]
    if status_opt == "Benar (True)":
        df_f = df_f[df_f["is_correct"] == True]
    elif status_opt == "Salah (False)":
        df_f = df_f[df_f["is_correct"] == False]

    if df_f.empty:
        st.info("Tidak ada baris prediksi yang cocok dengan filter aktif.")
        return

    eval_rows = df_f[df_f["is_correct"].isin([True, False])]
    acc_pct = (eval_rows["is_correct"] == True).mean() * 100 if not eval_rows.empty else 0.0
    avg_conf = df_f["confidence"].mean() * 100 if "confidence" in df_f.columns and df_f["confidence"].notna().any() else 0.0
    mr_pct = df_f["is_multi_role"].mean() * 100 if "is_multi_role" in df_f.columns and df_f["is_multi_role"].notna().any() else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(_kpi_card("Total Prediksi Terfilter", f"{len(df_f):,}", f"{len(sel_cats)} kategori aktif"), unsafe_allow_html=True)
    k2.markdown(_kpi_card("Akurasi Sampel", f"{acc_pct:.1f}%", f"{int((eval_rows['is_correct'] == True).sum()):,} benar / {int((eval_rows['is_correct'] == False).sum()):,} salah"), unsafe_allow_html=True)
    k3.markdown(_kpi_card("Rata-rata Confidence", f"{avg_conf:.1f}%", "Skor keyakinan model"), unsafe_allow_html=True)
    k4.markdown(_kpi_card("Lowongan Multi-Role", f"{mr_pct:.1f}%", "Memiliki >1 peran kerja"), unsafe_allow_html=True)

    c_left, c_right = st.columns([1.15, 1.0])
    with c_left:
        st.markdown("##### Akurasi prediksi per kategori (benar vs salah)")
        acc_mode = st.radio("Mode Tampilan Akurasi:", ["Jumlah Lowongan", "Persentase Akurasi (100%)"], horizontal=True, key="prd_acc_mode")
        eval_cat = df_f[df_f["is_correct"].isin([True, False])].copy()
        if not eval_cat.empty:
            eval_cat["Status"] = eval_cat["is_correct"].map({True: "Benar (True)", False: "Salah (False)"})
            grp = eval_cat.groupby(["predicted_category", "Status"]).size().reset_index(name="Jumlah")
            order_cats = (
                eval_cat.groupby("predicted_category").size().sort_values(ascending=False).index.tolist()
            )
            if acc_mode == "Persentase Akurasi (100%)":
                totals = grp.groupby("predicted_category")["Jumlah"].transform("sum")
                grp["Nilai"] = grp["Jumlah"] / totals * 100
                x_col, x_title, txt_fmt = "Nilai", "Persentase (%)", ".1f"
            else:
                grp["Nilai"] = grp["Jumlah"]
                x_col, x_title, txt_fmt = "Nilai", "Jumlah Lowongan", ","

            fig_acc = px.bar(
                grp,
                x=x_col,
                y="predicted_category",
                color="Status",
                orientation="h",
                barmode="stack",
                text_auto=txt_fmt,
                category_orders={"predicted_category": order_cats, "Status": ["Benar (True)", "Salah (False)"]},
                color_discrete_map={"Benar (True)": "#3FB950", "Salah (False)": "#F85149"},
                template="plotly_dark",
                labels={"predicted_category": "Kategori Prediksi", x_col: x_title},
            )
            fig_acc.update_layout(height=440, margin=dict(l=10, r=20, t=10, b=20), legend=dict(orientation="h", y=1.06))
            st.plotly_chart(fig_acc, use_container_width=True)
        else:
            st.info("Kolom status kebenaran (`is_correct`) tidak tersedia pada data terfilter.")

    with c_right:
        multi_dates = not df_trends.empty and "prediction_date" in df_trends.columns and df_trends["prediction_date"].nunique() > 1
        if multi_dates:
            st.markdown("##### Tren prediksi harian per kategori")
            tr_f = df_trends[df_trends["predicted_category"].isin(sel_cats)]
            fig_tr = px.line(
                tr_f,
                x="prediction_date",
                y="total_predictions",
                color="predicted_category",
                markers=True,
                template="plotly_dark",
                labels={"prediction_date": "Tanggal", "total_predictions": "Jumlah Prediksi", "predicted_category": "Kategori"},
            )
            fig_tr.update_layout(height=475, margin=dict(l=10, r=10, t=30, b=20))
            st.plotly_chart(fig_tr, use_container_width=True)
        else:
            st.markdown("##### Jumlah prediksi dan rata-rata confidence")
            cat_stats = (
                df_f.groupby("predicted_category", as_index=False)
                .agg(total_predictions=("job_id", "count"), avg_conf=("confidence", "mean"))
                .sort_values("total_predictions", ascending=False)
            )
            fig_combo = go.Figure()
            fig_combo.add_trace(
                go.Bar(
                    name="Jumlah Prediksi",
                    x=cat_stats["predicted_category"],
                    y=cat_stats["total_predictions"],
                    marker_color="#58A6FF",
                    yaxis="y",
                )
            )
            fig_combo.add_trace(
                go.Scatter(
                    name="Rata-rata Confidence (%)",
                    x=cat_stats["predicted_category"],
                    y=(cat_stats["avg_conf"] * 100).round(1),
                    mode="lines+markers",
                    line=dict(color="#E3B341", width=2.5),
                    yaxis="y2",
                )
            )
            fig_combo.update_layout(
                template="plotly_dark",
                height=475,
                xaxis=dict(tickangle=38),
                yaxis=dict(title="Jumlah Prediksi"),
                yaxis2=dict(title="Confidence (%)", overlaying="y", side="right", range=[0, 105]),
                legend=dict(orientation="h", y=1.08, x=0),
                margin=dict(l=10, r=10, t=35, b=40),
            )
            st.plotly_chart(fig_combo, use_container_width=True)

    st.markdown("---")
    st.markdown("##### Eksplorasi dan audit sampel prediksi")
    search_title = st.text_input("Cari Judul Pekerjaan atau Lokasi:", placeholder="Ketik kata kunci (mis. Engineer, Jakarta, Barista)...", key="prd_search")
    df_table = df_f.copy()
    if search_title.strip():
        kw = search_title.strip()
        m = df_table["job_title"].astype(str).str.contains(kw, case=False, na=False)
        if "location" in df_table.columns:
            m = m | df_table["location"].astype(str).str.contains(kw, case=False, na=False)
        df_table = df_table[m]

    show_cols = [c for c in ["job_title", "location", "job_type", "actual_category", "predicted_category", "confidence", "is_correct", "salary_min", "salary_max"] if c in df_table.columns]
    st.caption(f"Menampilkan **{len(df_table):,}** baris prediksi:")
    st.dataframe(df_table[show_cols].head(500), use_container_width=True, height=360, hide_index=True)
    st.download_button(
        "📥 Download Data Prediksi Terfilter (CSV)",
        data=df_table[show_cols].to_csv(index=False).encode("utf-8-sig"),
        file_name="prediction_analytics_filtered.csv",
        mime="text/csv",
    )


def _render_tableau_embed_mode() -> None:
    dashboards = {
        "Dashboard 1: Job Market Overview": {
            "env": "TABLEAU_DASHBOARD_MARKET_URL",
            "views": "`vw_job_category_distribution`, `vw_job_location_distribution`",
            "metrics": "Total lowongan, distribusi kategori, dan sebaran lokasi.",
        },
        "Dashboard 2: Skills Analysis": {
            "env": "TABLEAU_DASHBOARD_SKILLS_URL",
            "views": "`vw_top_skills`",
            "metrics": "Top skills keseluruhan dan perbandingan antar kategori.",
        },
        "Dashboard 3: Model Performance": {
            "env": "TABLEAU_DASHBOARD_MODEL_URL",
            "views": "`vw_model_performance`",
            "metrics": "Accuracy, Precision, Recall, F1-score, dan komparasi LR vs Naive Bayes.",
        },
        "Dashboard 4: Prediction Analytics": {
            "env": "TABLEAU_DASHBOARD_PREDICTION_URL",
            "views": "`vw_prediction_summary`, `vw_prediction_trends`",
            "metrics": "Total prediksi, akurasi per kategori, riwayat, dan tren waktu.",
        },
    }
    selected_dash = st.radio("Pilih Dashboard Tableau:", list(dashboards.keys()), horizontal=True, key="tbl_embed_sel")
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
        st.info(f"URL embed untuk **{selected_dash}** belum dikonfigurasi (`{info['env']}`).")


def _render_static_png_mode() -> None:
    img_map = {
        "Dashboard 1: Job Market": "market.png",
        "Dashboard 2: Skills Analysis": "skills.png",
        "Dashboard 3: Model Performance": "model.png",
        "Dashboard 4: Prediction Analytics": "prediction.png",
    }
    sel = st.radio("Pilih Pratinjau Gambar Tableau:", list(img_map.keys()), horizontal=True, key="tbl_png_sel")
    img_path = os.path.join(EXPORTS_DIR, "dashboards", img_map[sel])
    if os.path.exists(img_path):
        st.image(img_path, use_container_width=True)
        st.caption(f"Pratinjau gambar statis (`tableau_exports/dashboards/{img_map[sel]}`).")
    else:
        st.info(f"Gambar `{img_path}` belum ditemukan.")


def render_interactive_analytics_page() -> None:
    """Render the main 4-dashboard interactive web analytics page."""
    st.markdown("## Analitik pasar kerja dan rekrutmen")
    st.markdown(
        "Ringkasan kebutuhan pasar kerja, keterampilan yang paling dicari, dan performa model klasifikasi dari Supabase SQL Views."
    )

    c_mode, c_src, c_ref = st.columns([2.2, 1.3, 0.7])
    with c_mode:
        view_mode = st.radio(
            "Mode tampilan:",
            ["Web interaktif", "Embed Tableau", "Pratinjau PNG Tableau"],
            horizontal=True,
            key="analytics_view_mode",
        )
    with c_src:
        src_choice = st.selectbox(
            "Sumber data:",
            ["Supabase Live (Fallback CSV)", "CSV Lokal (Cepat)"],
            key="analytics_data_src",
        )
    with c_ref:
        st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
        if st.button("Refresh data", use_container_width=True):
            load_analytics_views.clear()
            st.rerun()

    if view_mode == "Embed Tableau":
        _render_tableau_embed_mode()
        return
    if view_mode == "Pratinjau PNG Tableau":
        _render_static_png_mode()
        return

    prefer_supa = src_choice.startswith("Supabase")
    with st.spinner("Memuat data analitik..."):
        data = load_analytics_views(prefer_supabase=prefer_supa)

    st.caption(f"Sumber aktif: {data['source_label']}")

    tab_mkt, tab_sk, tab_mod, tab_prd = st.tabs([
        "1. Pasar kerja dan peta",
        "2. Keterampilan",
        "3. Performa model",
        "4. Analitik prediksi",
    ])
    with tab_mkt:
        _render_market_tab(data)
    with tab_sk:
        _render_skills_tab(data)
    with tab_mod:
        _render_model_tab(data)
    with tab_prd:
        _render_prediction_tab(data)
