# Arsitektur Sistem — Klasifikasi Lowongan Pekerjaan

> Dokumen ini menjelaskan arsitektur teknis pipeline klasifikasi lowongan
> pekerjaan berbasis **PySpark** dan **HDFS**, mulai dari data mentah
> hingga model, evaluasi, dan inferensi. Sistem mendukung **dua jalur
> eksekusi**: training cloud di **Google Colab** (jalur utama) dan
> pipeline lokal penuh di **WSL + HDFS** (jalur produksi/referensi).

---

## Daftar Isi

1. [Gambaran Umum](#1-gambaran-umum)
2. [Arsitektur Tingkat Tinggi](#2-arsitektur-tingkat-tinggi)
3. [Komponen Sistem](#3-komponen-sistem)
4. [Alur Data (Data Flow)](#4-alur-data-data-flow)
5. [Desain Machine Learning](#5-desain-machine-learning)
6. [Validasi & Pemilihan Model](#6-validasi--pemilihan-model)
7. [Struktur Penyimpanan Artefak](#7-struktur-penyimpanan-artefak)
8. [Struktur Kode Sumber](#8-struktur-kode-sumber)
9. [Lingkungan Eksekusi](#9-lingkungan-eksekusi)
10. [Alur Eksekusi Google Colab → HDFS](#10-alur-eksekusi-google-colab--hdfs)
11. [Prinsip Desain & Keputusan Teknis](#11-prinsip-desain--keputusan-teknis)
12. [Batasan Sistem](#12-batasan-sistem)
13. [Peta Jalan Perbaikan](#13-peta-jalan-perbaikan)

---

## 1. Gambaran Umum

Sistem ini melakukan **klasifikasi kategori lowongan pekerjaan** dari teks
lowongan (judul, deskripsi, dan atribut terstruktur) ke dalam 13 kelas
kategori. Komputasi machine learning berjalan di **Apache Spark (PySpark)**;
penyimpanan hasil terdistribusi menggunakan **HDFS pseudo-distributed**.

Terdapat **dua jalur eksekusi yang saling melengkapi**:

| Jalur | Peran | Mesin | Keterangan |
|---|---|---|---|
| **Google Colab** | Training & evaluasi (jalur utama saat ini) | Cloud Google (RAM ±12 GB) | Notebook `klasifikasi_lowongan_pyspark_colab.ipynb`, durasi ±3–5 menit, tanpa membebani laptop |
| **WSL + HDFS lokal** | Penyimpanan artefak, pipeline produksi, inferensi | Laptop (Spark `local[2]`) | `src/run_pipeline.py` + `src/predict.py`, root output berversi |

| Aspek | Nilai |
|---|---|
| Sumber data mentah | `merged_jobs.csv` (~78.604 baris, 17 kolom) |
| Input training Colab | `data/merged_jobs_clean.csv` (hasil cleaning) |
| Jumlah kelas | 13 kategori pekerjaan |
| Kandidat model | 3 fitur × 2 algoritma = **6 pipeline** |
| Algoritma | Logistic Regression (multinomial), Naive Bayes (multinomial) |
| Fitur | `title`, `text` (judul+deskripsi), `all` (teks+kategorikal) |
| Seleksi model | Weighted F1 pada validation set |
| Winner saat ini | `title__lr` — Accuracy **74,35%**, F1 weighted **73,72%** |

---

## 2. Arsitektur Tingkat Tinggi

```text
┌──────────────────────────────────────────────────────────────────────┐
│                          LAPISAN DATA                                │
│                                                                      │
│   merged_jobs.csv (17 kolom)                                         │
│        │ cleaning (src/clean_merged_jobs.py)                         │
│        ▼                                                             │
│   data/merged_jobs_clean.csv ──────────────┐                         │
│   HDFS: /data/raw/merged/ (jalur lokal)    │ upload manual           │
└───────────────────────────────┬────────────┴─────────────────────────┘
                                │
              ┌─────────────────┴──────────────────┐
              ▼                                    ▼
┌───────────────────────────────┐   ┌──────────────────────────────────┐
│  JALUR A: GOOGLE COLAB (☁️)    │   │  JALUR B: WSL + SPARK LOKAL (💻) │
│  notebook klasifikasi_...      │   │  src/run_pipeline.py             │
│  _lowongan_pyspark_colab.ipynb │   │                                  │
│                                │   │  1. Profiling & Quality          │
│  1. Setup PySpark (8 GB)       │   │  2. Text Preparation (SQLTransf.)│
│  2. Ingestion + Profiling      │   │  3. Dedup Global (SHA256)        │
│  3. Preprocessing + Dedup      │   │  4. Split Stratified 80/20       │
│  4. Split Leakage-Free         │   │  5. Fit 6 Pipeline TF-IDF ► LR/NB│
│  5. Train 6 Pipeline LR/NB     │   │  6. Seleksi argmax weighted F1   │
│  6. Seleksi argmax weighted F1 │   │  7. Refit + Evaluasi test        │
│  7. Evaluasi test holdout      │   │  8. Export artefak berversi      │
│  8. Zip artefak ► auto-download│   └──────────────┬───────────────────┘
└───────────────┬───────────────┘                  │
                │ artifacts_hdfs.zip               │
                ▼                                  ▼
┌──────────────────────────────────────────────────────────────────────┐
│                      LAPISAN OUTPUT (HDFS)                           │
│                                                                      │
│   /output/jobs_baseline_colab/  ◄── hdfs dfs -put (hasil Colab)      │
│   /output/jobs_baseline_v1/     ◄── pipeline lokal (root berversi)   │
│   ├── metrics/ per_class/ confusion/ predictions/                    │
│   ├── models/{feature}__{algo}/  (PipelineModel, jalur lokal)        │
│   ├── splits/ label_mapping/ config.json provenance.json             │
│   └── SUCCESS.json            (penanda run selesai penuh)            │
└───────────────────────────────┬──────────────────────────────────────┘
                                ▼
┌──────────────────────────────┬───────────────────────────────────────┐
│   INFERENSI (predict.py)     │        DASHBOARD (Tableau)            │
│   load winner ► transform    │   agregat kecil CSV lokal             │
│   ► kategori + confidence    │   F1, confusion, distribusi           │
└──────────────────────────────┴───────────────────────────────────────┘
```

**Catatan pembagian peran:** Jalur A (Colab) memanfaatkan komputasi cloud
gratis untuk training berat; Jalur B (WSL lokal) menjaga kontrak artefak
berversi, model tersimpan lengkap, dan inferensi. Keduanya mengeksekusi
logika pipeline yang sama (normalisasi teks, split, 6 kandidat, metrik),
sehingga hasilnya konsisten secara metodologi.

---

## 3. Komponen Sistem

| Komponen | File | Tanggung Jawab |
|---|---|---|
| **Notebook Colab** | `klasifikasi_lowongan_pyspark_colab.ipynb` | Training 6 kandidat + evaluasi di cloud Google; mengekspor `artifacts_hdfs.zip` |
| **Pipeline utama (lokal)** | `src/run_pipeline.py` | Orkestrasi seluruh tahap: profiling, dedup, split, training 6 kandidat, seleksi, evaluasi, export |
| **Transformasi bersama** | `src/common.py` | Pembacaan CSV, normalisasi teks, dedup hash, split stratified, builder pipeline ML, evaluasi metrik, I/O artefak |
| **Konfigurasi** | `src/configuration.py` | Load & validasi `config/settings.json`, resolusi stopwords |
| **Inferensi** | `src/predict.py` | Memuat model winner tersimpan dan melakukan prediksi tanpa fitting ulang |
| **Konfigurasi runtime** | `config/settings.json` | Path input/output, seed, rasio split, vocab, hyperparameter LR/NB |
| **Data cleaning awal** | `src/clean_merged_jobs.py` | Sanitasi teks, remap kategori, dedup, audit gaji (pra-pipeline); menghasilkan `data/merged_jobs_clean.csv` |
| **Panduan Colab** | `CARA_MENJALANKAN_COLAB.md` | Langkah upload notebook/dataset, Run all, download ZIP, dan impor ke HDFS |

---

## 4. Alur Data (Data Flow)

### 4.1 Ingesti & Profiling

```text
CSV mentah (17 kolom, semua string)
    │
    ├── Validasi header & urutan kolom (FAILFAST pada malformed record)
    ├── Normalisasi source kosong ──► 'unknown' (tidak menebak platform)
    └── Simpan profil missing values & distribusi sumber  ──► quality/*
```

### 4.2 Normalisasi Teks

Dilakukan melalui **SQLTransformer** (bukan Python UDF) agar portabel dan
deterministik di seluruh worker:

```text
lowercase
  ► hapus URL (http/https/www)
  ► hapus tag HTML & sebagian entitas (&nbsp; &amp; &#NNN;)
  ► preservasi istilah teknis: C++ → cplusplus, C# → csharp
  ► hapus simbol non-alfanumerik (regex Unicode \p{L}\p{N})
  ► rapikan whitespace
```

Deskripsi memakai prioritas: `job_description` bila terisi, jika kosong
gabungan `job_requirements + job_responsibilities` — **tanpa penggandaan**
ketiganya.

### 4.3 Deduplikasi Global

```text
group_id = SHA256(judul_normal + deskripsi_normal)
    │
    ├── Kelompok teks identik digabung (mencegah salinan lintas sumber
    │   menyeberang ke train dan test sekaligus)
    ├── Label konflik diselesaikan dengan suara mayoritas
    └── Jumlah grup & konflik disimpan untuk audit
```

### 4.4 Split Stratified Deterministik

```text
Outer split : train 80% / test 20%   (stratified per category_label)
Inner split : inner-train 80% / inner-val 20%  (dari train, seed+1)
Urutan      : xxhash64(group_id, seed)  ──► deterministik & reprodusibel
```

Aturan kelas kecil: kelas singleton masuk train-only; kelas ≥2 dijamin
minimal satu sampel di train dan test. Pemeriksaan: tidak ada `group_id`
yang muncul di dua split sekaligus.

---

## 5. Desain Machine Learning

### 5.1 Enam Kandidat Pipeline

| Varian fitur | Isi fitur | LR | NB |
|---|---|:--:|:--:|
| `title` | TF-IDF judul | ✔ | ✔ |
| `text` | TF-IDF (judul + deskripsi) | ✔ | ✔ |
| `all` | TF-IDF teks + OHE (lokasi, jenis, pengalaman, pendidikan) | ✔ | ✔ |

### 5.2 Tahapan Pipeline (Spark ML)

```text
┌─────────────────────────────────────────────────────────────┐
│ 1. SQLTransformer     normalisasi teks (§4.2)               │
│ 2. RegexTokenizer     split whitespace, minTokenLength=1    │
│ 3. StopWordsRemover   stopwords_id.txt + default English    │
│ 4. CountVectorizer    vocabSize=30.000, minDF=2             │
│ 5. IDF                pembobotan TF-IDF                     │
│ 6. StringIndexer+OHE  (khusus varian 'all', 4 kolom kategori)│
│ 7. VectorAssembler    penggabungan fitur                    │
│ 8. Classifier         LogisticRegression (multinomial)      │
│                       atau NaiveBayes (multinomial)         │
└─────────────────────────────────────────────────────────────┘
```

**Hyperparameter** (`config/settings.json`):

| Parameter | Nilai | Keterangan |
|---|---|---|
| `lr.maxIter` | 100 | Maksimum iterasi LBFGS |
| `lr.regParam` | 0.1 | Regularisasi L2 |
| `lr.elasticNetParam` | 0.0 | L2 murni |
| `nb.smoothing` | 1.0 | Laplace smoothing |
| `features.vocab_size` | 30.000 | Batas vocabulary |
| `features.min_df` | 2.0 | Frekuensi dokumen minimum |

**Invariant NB:** semua fitur nonnegatif (TF-IDF dan OHE memang nonnegatif),
dengan pemeriksaan tambahan pada runtime.

---

## 6. Validasi & Pemilihan Model

```text
Fit 6 pipeline pada INNER-TRAIN
        │
        ▼
Evaluasi pada INNER-VALIDATION
        │
        ▼
Pilih argmax weighted-F1  (tie-break: run_id alfabetis)
        │  ◄── keputusan DIBEKUKAN di sini (selection.json)
        ▼
Refit ke-6 pipeline pada FULL OUTER TRAIN
        │
        ▼
Evaluasi ke-6 pada TEST (perbandingan, BUKAN seleksi ulang)
```

Prinsip yang dijaga:

- **Test set tidak pernah dipakai untuk memilih atau mengubah model.**
  Mengubah parameter setelah melihat test membatalkan status holdout.
- Label indexer (`alphabetAsc`) dipelajari pada inner-train yang dijamin
  mencakup seluruh label train, dan mapping yang sama dipakai identik
  saat refit dan inferensi.
- Metrik yang dihitung: accuracy, precision/recall/F1 weighted, macro F1
  (mencakup seluruh label train, zero-denominator → 0), per-class
  precision/recall/F1/support, dan confusion matrix bernama (long sparse).

---

## 7. Struktur Penyimpanan Artefak

Seluruh output berada di bawah **satu root HDFS berversi** — tanpa
overwrite; keberhasilan penuh ditandai `SUCCESS.json`.

```text
hdfs://localhost:9000/output/jobs_baseline_v1/
├── config.json              # konfigurasi resolved (termasuk stopwords)
├── provenance.json          # metadata run
├── quality/                 # profil missing values & sumber
├── processed/               # data hasil normalisasi + dedup (parquet)
├── splits/
│   ├── data/                # partisi train/val/test
│   └── assignments/         # assignment per group_id (audit)
├── label_indexer/           # StringIndexerModel
├── label_mapping/           # indeks ↔ nama kategori
├── labels.json              # daftar label final
├── validation_metrics/      # skor validation 6 kandidat
├── selection.json           # winner + alasan seleksi
├── models/{feature}__{lr|nb}/   # PipelineModel lengkap (siap inferensi)
├── metrics/                 # metrik test agregat per run
├── per_class/{run}/         # precision/recall/F1 per kategori
├── confusion/{run}/         # confusion matrix (long format)
├── predictions/{run}/       # prediksi per baris + prob_json
├── dashboard/*.csv          # agregat kecil untuk Tableau (coalesce(1))
└── SUCCESS.json             # {winner, accuracy, f1_weighted, timestamp}
```

Ekspor CSV dashboard dilakukan **tanpa `toPandas`**: `coalesce(1)` lalu
rename part-file melalui Hadoop FileSystem API — aman untuk dataset besar.

---

## 8. Struktur Kode Sumber

```text
tugas akhir/
├── config/
│   ├── settings.json        # konfigurasi terpusat
│   └── stopwords_id.txt     # stopwords Bahasa Indonesia (baseline proyek)
├── src/
│   ├── run_pipeline.py      # entry point training & evaluasi (lokal/HDFS)
│   ├── predict.py           # entry point inferensi (tanpa fit)
│   ├── common.py            # transformasi, pipeline builder, evaluasi, I/O
│   ├── configuration.py     # load & validasi konfigurasi
│   └── clean_merged_jobs.py # sanitasi & remap pra-pipeline
├── tests/                   # unit test stdlib (tanpa PySpark)
├── data/
│   └── merged_jobs_clean.csv# input training untuk notebook Colab
├── klasifikasi_lowongan_pyspark_colab.ipynb  # pipeline training cloud
├── dashboard_v1/            # ekspor agregat untuk Tableau
├── artifacts_hdfs/          # salinan lokal artefak hasil run
├── merged_jobs.csv          # dataset gabungan mentah
├── arsitektur.md            # dokumen ini
├── CARA_MENJALANKAN_COLAB.md# panduan eksekusi Google Colab
├── prd.md / produksi.md     # rancangan awal (dipertahankan)
└── README.md                # panduan menjalankan & metodologi
```

---

## 9. Lingkungan Eksekusi

Sistem mempunyai dua lingkungan eksekusi yang masing-masing memainkan peran
berbeda:

### 9.1 Google Colab — Training Cloud (jalur utama)

| Komponen | Nilai |
|---|---|
| Platform | Google Colab (runtime gratis) |
| RAM sesi | ±12 GB |
| PySpark | terinstal via `pip install pyspark` di cell pertama |
| SparkSession | `spark.driver.memory = 8g`, `shuffle.partitions = 8` |
| Input | `merged_jobs_clean.csv` (di-upload manual ke sesi) |
| Output | `artifacts_hdfs.zip` (ter-download otomatis ke browser) |
| Durasi | ±3–5 menit per run penuh |

### 9.2 WSL + HDFS Lokal — Penyimpanan & Produksi

| Komponen | Versi / Nilai |
|---|---|
| Runtime | **WSL** (bukan Python Windows) |
| Python | 3.10 (venv `.venv`) |
| PySpark | 3.5.3 |
| Java | 8u504 (≥8u371 sesuai dukungan Spark 3.5; Java 11/17 juga didukung) |
| Hadoop | pseudo-distributed, NameNode `hdfs://localhost:9000` |
| Spark master | `local[2]` (satu mesin, **bukan** cluster multi-mesin) |
| Driver memory | 4 GB (`--driver-memory 4g`) |

### Menjalankan Pipeline Lokal

```bash
cd '/mnt/e/semester 7/big data/tugas akhir'
source .venv/bin/activate
export PYSPARK_PYTHON="$(pwd)/.venv/bin/python"
spark-submit --master 'local[2]' --driver-memory 4g \
  src/run_pipeline.py --config config/settings.json \
  --output hdfs://localhost:9000/output/jobs_baseline_v1
```

### Menjalankan Inferensi

```bash
spark-submit --master 'local[2]' --driver-memory 4g src/predict.py \
  --artifacts hdfs://localhost:9000/output/jobs_baseline_v1 \
  --input hdfs://localhost:9000/data/raw/new/canonical_jobs.csv \
  --output hdfs://localhost:9000/output/jobs_predictions_v1
```

---

## 10. Alur Eksekusi Google Colab → HDFS

Alur operasional end-to-end yang dipakai saat ini (rincian langkah demi
langkah tersedia di `CARA_MENJALANKAN_COLAB.md`):

```text
1. colab.research.google.com
      └── Upload notebook: klasifikasi_lowongan_pyspark_colab.ipynb

2. Upload dataset bersih
      └── data/merged_jobs_clean.csv  (widget upload / panel kiri Colab)

3. Runtime → Run all  (±3–5 menit, training di cloud Google)
      ├── Setup PySpark & SparkSession (8 GB)
      ├── Ingestion + profiling 13 kategori
      ├── Preprocessing, deduplikasi, split leakage-free
      ├── Training 6 pipeline (LR & NB × 3 set fitur)
      ├── Evaluasi holdout (accuracy, F1, confusion matrix)
      └── Ekspor + zip artefak

4. Browser otomatis mengunduh  📦 artifacts_hdfs.zip
      └── metrics.csv, validation_metrics.csv, per_class.csv,
          confusion.csv, predictions_winner.csv, SUCCESS.json

5. Ekstrak ZIP di laptop, lalu impor ke HDFS via terminal WSL:
      hdfs dfs -mkdir -p /output/jobs_baseline_colab
      hdfs dfs -put artifacts_hdfs/* /output/jobs_baseline_colab/
      hdfs dfs -ls /output/jobs_baseline_colab/
```

**Alasan desain:** komputasi training yang berat dipindahkan ke cloud
gratis, sementara laptop cukup menjalankan HDFS sebagai lapisan
penyimpanan terdistribusi — sesuai fokus mata kuliah Big Data tanpa
membebani perangkat lokal.

---

## 11. Prinsip Desain & Keputusan Teknis

| Prinsip | Implementasi |
|---|---|
| **Reprodusibilitas** | Seed tetap, hash-based split, split & assignment disimpan |
| **Anti data-leakage** | Dedup global sebelum split; indexer/OHE fit hanya di train; test dibekukan |
| **Tanpa Python UDF di hot path** | Normalisasi via SQLTransformer; probabilitas via `vector_to_array` |
| **Tanpa collect besar** | Hanya agregat kecil dan metadata yang dibawa ke driver |
| **Immutability output** | Root berversi, gagal → root parsial untuk diagnosis, `SUCCESS.json` sebagai kontrak selesai |
| **Keterlacakan (provenance)** | `config.json`, `provenance.json`, assignment split, dan audit konflik label ikut tersimpan |
| **Kejujuran evaluasi** | README menegaskan label belum tervalidasi sebagai ground truth; metrik = kesesuaian terhadap label tersedia |

---

## 12. Batasan Sistem

Batasan berikut diketahui dan didokumentasikan secara eksplisit:

1. **Label belum tervalidasi** — kualitas ground truth belum diaudit;
   analisis `per_class.csv` mengindikasikan inkonsistensi label
   (contoh: *cook helper* berlabel IT & Engineering; kelas `Other`
   recall hanya ~11%).
2. **Sesi Colab bersifat temporer** — dataset harus di-upload ulang setiap
   sesi baru; artefak harus segera diunduh dan diamankan ke HDFS.
3. **Single machine** — baik Colab maupun `local[2]` + HDFS
   pseudo-distributed bukan klaster produksi.
4. **Fitur leksikal sederhana** — TF-IDF unigram; belum ada bigram,
   character n-gram, atau embedding semantik.
5. **Hyperparameter tetap** — belum ada grid search / cross-validation.
6. **Deskripsi menurunkan skor** — varian `text`/`all` saat ini lebih
   rendah dari `title` saja (indikasi noise pada deskripsi panjang).
7. **Confidence belum terkalibrasi** — skor probabilitas maksimum bukan
   jaminan kebenaran.
8. **Parsing HTML parsial** — normalisasi teks bukan parser HTML lengkap
   dan bukan stemming.

---

## 13. Peta Jalan Perbaikan

Urutan prioritas berdasarkan diagnosis artefak hasil run:

| # | Inisiatif | Tujuan | Status |
|---|---|---|---|
| 1 | **Audit label & aturan kategori** (prioritas `IT & Engineering`, `Other`, judul identik berlabel ganda) | Memperbaiki ground truth sebelum tuning model | Direncanakan |
| 2 | Stratified **group-aware cross-validation** di development set | Seleksi model stabil tanpa menyentuh holdout | Direncanakan |
| 3 | Fitur **unigram + bigram** & character n-gram | Menangkap frasa ("account executive", "customer service") | Direncanakan |
| 4 | Fitur judul & deskripsi **terpisah berbobot** | Mengurangi noise deskripsi panjang | Direncanakan |
| 5 | **Tuning hyperparameter** (regParam LR, smoothing NB) | Mengoptimalkan macro F1 | Direncanakan |
| 6 | **Class weighting** & fokus kelas kecil | Menaikkan recall `Customer Service`, `Design & Media`, `Other` | Direncanakan |
| 7 | Holdout final baru untuk evaluasi pasca-perbaikan | Menjaga kejujuran evaluasi | Direncanakan |
| 8 | Dashboard Tableau + threshold "perlu review" berbasis confidence | Operasionalisasi hasil | Direncanakan |

---

*Dokumen arsitektur ini selaras dengan `README.md`,
`CARA_MENJALANKAN_COLAB.md`, dan kondisi artefak hasil run di
`artifacts_hdfs/`. Perubahan arsitektur besar sebaiknya diperbarui di
semua dokumen terkait.*
