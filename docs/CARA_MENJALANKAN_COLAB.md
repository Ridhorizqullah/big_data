# 🚀 Cara Menjalankan Pipeline di Google Colab

Panduan ini menjelaskan langkah demi langkah menjalankan pipeline klasifikasi
lowongan kerja berbasis **PySpark** di Google Colab, dari upload notebook
hingga mengunduh hasil artefak dan memasukkannya ke **HDFS** lokal.

> **Kenapa Colab?** Training dijalankan di cloud Google (RAM ±12 GB),
> sehingga laptop Anda tidak terbebani. Durasi total sekitar **3–5 menit**.

---

## Prasyarat

| Kebutuhan | Keterangan |
|---|---|
| Akun Google | Untuk mengakses Google Colab |
| 📂 `klasifikasi_lowongan_pyspark_colab.ipynb` | Notebook pipeline (sudah ada di folder proyek) |
| 📂 `data/merged_jobs_clean.csv` | Dataset bersih hasil tahap cleaning |
| Koneksi internet | Untuk upload dataset & download hasil |

---

## Langkah 1 — Buka Google Colab

Buka [colab.research.google.com](https://colab.research.google.com), lalu:

1. Klik menu **File → Upload notebook** (atau tombol **Upload** di halaman awal).
2. Pilih berkas **`klasifikasi_lowongan_pyspark_colab.ipynb`**.
3. Notebook akan terbuka dengan 8 bagian bernomor yang sudah tersusun rapi.

## Langkah 2 — Upload Dataset Bersih

Pada **cell bagian 2** (*Unggah Dataset Bersih*), unggah file:

```
📂 data/merged_jobs_clean.csv
```

Dua cara yang bisa dipilih:

- **Widget upload:** jalankan cell-nya, lalu klik **Choose Files** dan pilih
  `merged_jobs_clean.csv` dari komputer Anda.
- **Panel kiri Colab:** klik ikon folder 📁 → tombol upload → pilih file yang sama.

Jika file sudah terunggah, notebook akan menampilkan konfirmasi:

```
✔ File dataset 'merged_jobs_clean.csv' sudah tersedia di Colab.
```

## Langkah 3 — Jalankan Seluruh Cell

Klik menu **Runtime → Run all** (atau `Ctrl+F9`).

Yang terjadi secara otomatis di cloud Google:

| Tahap | Proses |
|---|---|
| 1. Setup | Install PySpark & membuat SparkSession (memori 8 GB) |
| 2. Ingestion | Membaca CSV ke Spark DataFrame + profiling 13 kategori |
| 3. Preprocessing | Normalisasi teks, deduplikasi, split leakage-free (Train/Validation/Test) |
| 4. Training | Melatih **6 baseline model** (Logistic Regression & Naive Bayes × 3 set fitur) |
| 5. Evaluasi | Akurasi, Weighted F1, Macro F1, Confusion Matrix pada test holdout |
| 6. Ekspor | Mengemas artefak menjadi **`artifacts_hdfs.zip`** |

⏱️ **Durasi:** ±3–5 menit. Proses training berjalan sepenuhnya di server
Google — laptop Anda bebas dipakai untuk hal lain.

## Langkah 4 — Download Hasil Otomatis

Di akhir eksekusi cell terakhir, browser akan **otomatis mengunduh** berkas:

```
📦 artifacts_hdfs.zip
```

Isi arsip tersebut (identik dengan struktur output HDFS proyek):

```
artifacts_hdfs/
├── metrics.csv              # skor test 6 kandidat model
├── validation_metrics.csv   # skor validation (dasar pemilihan winner)
├── per_class.csv            # precision/recall/F1 per kategori
├── confusion.csv            # confusion matrix (long format)
├── predictions_winner.csv   # prediksi model terbaik per baris
└── SUCCESS.json             # ringkasan: winner, accuracy, f1_weighted
```

---

## Langkah 5 — Masukkan Hasil ke HDFS di Laptop (WSL)

Setelah mengunduh `artifacts_hdfs.zip`, ekstrak di laptop Anda, lalu jalankan
perintah berikut di **terminal WSL**:

```bash
# 1. Masuk ke direktori tugas akhir
cd "/mnt/e/semester 7/big data/tugas akhir"

# 2. Buat folder tujuan di HDFS (jika belum ada)
hdfs dfs -mkdir -p /output/jobs_baseline_colab

# 3. Upload hasil prediksi dan metrik ke HDFS
hdfs dfs -put artifacts_hdfs/* /output/jobs_baseline_colab/

# 4. Verifikasi file sudah masuk ke HDFS
hdfs dfs -ls /output/jobs_baseline_colab/
```

---

## Troubleshooting

| Gejala | Penyebab umum | Solusi |
|---|---|---|
| `FileNotFoundError: merged_jobs_clean.csv` | Dataset belum di-upload | Ulangi Langkah 2, pastikan nama file persis sama |
| Sesi Colab terputus | Batas idle/runtime gratis | Runtime → **Reconnect**, lalu Run all kembali (upload ulang dataset bila hilang) |
| Download ZIP tidak muncul | Pop-up browser diblokir | Izinkan pop-up untuk colab.research.google.com, jalankan ulang cell ekspor |
| Error memori Spark | RAM sesi penuh | **Runtime → Restart runtime**, lalu Run all dari awal |
| `hdfs dfs` tidak dikenali di WSL | Hadoop belum berjalan | Jalankan `start-dfs.sh`, cek dengan `jps` lalu ulangi Langkah 5 |

---

## Ringkasan Satu Halaman

```text
Upload notebook ──► Upload merged_jobs_clean.csv ──► Run all
        │                                                  │
        │        (3–5 menit training di cloud Google)      │
        ▼                                                  ▼
  artifacts_hdfs.zip terunduh otomatis ──► hdfs dfs -put ke /output/
```

🎉 **Selamat!** Pipeline Big Data Anda berjalan end-to-end: komputasi
terdistribusi PySpark di cloud, penyimpanan hasil di HDFS lokal.
