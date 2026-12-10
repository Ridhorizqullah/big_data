# Panduan Integrasi & Deployment: Streamlit + PySpark + Supabase + Tableau

## 1. Setup Database Supabase PostgreSQL
1. Buat project baru di [supabase.com](https://supabase.com).
2. Buka **SQL Editor**, salin isi file [schema_and_views.sql](file:///e:/semester%207/big%20data/tugas%20akhir/sql/schema_and_views.sql), lalu jalankan (**Run**).
3. Salin `.env.example` menjadi `.env` (dan `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml`), lalu isi `SUPABASE_URL`, `SUPABASE_ANON_KEY`, dan `SUPABASE_SERVICE_ROLE_KEY`.
4. Isi data awal kategori, metrik evaluasi, dan sampel prediksi test set:
   ```bash
   python scripts/seed_supabase.py --artifacts output_job_classification --max-rows 500
   ```

## 2. Ekspor Model PySpark & Menjalankan Inference API
Karena Vercel Serverless tidak mendukung JVM PySpark dan WebSocket persisten Streamlit, layanan inferensi PySpark dipisahkan menjadi microservice FastAPI berbasis Docker (`inference_service/`):

1. Ekspor model PySpark (jalankan di Google Colab / Linux / Spark cluster yang memiliki dataset `merged_jobs_clean_v2.csv`):
   ```bash
   python scripts/export_pyspark_models.py --data merged_jobs_clean_v2.csv --out saved_models/v2
   ```
2. Jalankan Inference API secara lokal atau deploy container ke **Render / Railway / HuggingFace Spaces**:
   ```bash
   cd inference_service
   docker build -t pyspark-job-api .
   docker run -p 8000:8000 -v $(pwd)/../saved_models/v2:/app/saved_models/v2 pyspark-job-api
   ```
3. Set `PYSPARK_API_URL` di `.env` / `.streamlit/secrets.toml` ke URL service tersebut.

## 3. Deployment Frontend Streamlit
* **Rekomendasi Utama:** Deploy [app.py](file:///e:/semester%207/big%20data/tugas%20akhir/app.py) ke **Streamlit Community Cloud** (gratis, native WebSocket) dan masukkan kredensial pada menu **App Settings → Secrets** sesuai format `.streamlit/secrets.toml.example`.
* **Peran Vercel (Jika Tetap Dibutuhkan):** Gunakan Vercel hanya untuk halaman landing statis / redirect domain menuju URL Streamlit Cloud.

## 4. Konfigurasi 4 Dashboard Tableau
1. Di **Tableau Desktop / Tableau Cloud**, pilih konektor **PostgreSQL**.
2. Masukkan host, port (`5432` atau `6543` pooler), database (`postgres`), user, dan password Supabase (SSL mode: `Require`).
3. Gunakan 6 SQL Views berikut agar bebas duplikasi:
   * **Dashboard 1 (Job Market Overview):** `vw_job_category_distribution`, `vw_job_location_distribution`
   * **Dashboard 2 (Skills Analysis):** `vw_top_skills`
   * **Dashboard 3 (Model Performance):** `vw_model_performance`
   * **Dashboard 4 (Prediction Analytics):** `vw_prediction_summary`, `vw_prediction_trends`
4. Publikasikan ke **Tableau Public** (gratis, embed langsung) atau **Tableau Cloud** (butuh izin akses / Connected Apps jika privat), lalu isi variabel `TABLEAU_DASHBOARD_*_URL` di `.streamlit/secrets.toml`.
