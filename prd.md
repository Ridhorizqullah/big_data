# PRD — Klasifikasi Kategori Lowongan Kerja Berbasis PySpark

**Mata Kuliah:** Big Data
**Anggota:**
- Muhammad Irfan Fauzi (20230140136)
- Muhammad Ridho Rizqullah (20230140131)

**Versi:** 1.0 (rancangan)
**Tanggal:** 31 Oktober 2026
**Status:** Draft — angka final menyusul setelah data JobStreet diterima

---

## 1. Ringkasan

Proyek ini membangun pipeline batch *end-to-end* untuk memprediksi kategori lowongan kerja dari teks lowongan berbahasa Indonesia dan Inggris. Dua algoritma klasifikasi teks dibandingkan pada representasi fitur TF-IDF, yaitu **Logistic Regression** (diskriminatif) dan **Multinomial Naive Bayes** (generatif), menggunakan **Spark MLlib** agar pemrosesan dapat berjalan terdistribusi di atas **HDFS**.

Keluaran akhir berupa pipeline yang dapat dijalankan ulang (ingest → HDFS → preprocessing → pemodelan → evaluasi → ekspor → dashboard) beserta dashboard yang menampilkan **hasil model**, bukan sekadar grafik data mentah.

Dokumen ini berfokus pada **rancangan sistem, arsitektur, kebutuhan fungsional, dan kriteria penerimaan**. Nilai metrik final belum ditetapkan karena dua berkas data JobStreet belum tersedia.

---

## 2. Latar Belakang & Pernyataan Masalah

Platform lowongan kerja daring mengumpulkan ribuan posting baru dengan struktur dan gaya penulisan yang beragam. Setiap perusahaan menulis judul dan deskripsi pekerjaan dengan caranya sendiri, sehingga posisi yang sama dapat muncul dengan nama berbeda — misalnya "Staf Penagihan Lapangan", "Field Collection", dan "Kolektor". Teks lowongan di Indonesia juga bercampur antara bahasa Indonesia dan Inggris.

Pengategorian manual tidak skalabel dan rawan tidak konsisten, padahal kategori yang rapi dibutuhkan untuk pencarian, rekomendasi, dan analisis pasar kerja. Diperlukan pendekatan otomatis berbasis machine learning yang diproses secara terdistribusi.

**Pernyataan masalah:** Bagaimana memprediksi kategori lowongan secara otomatis dan konsisten dari teks lowongan serta atribut terstruktur, dan seberapa besar nilai tambah setiap jenis informasi terhadap performa model?

---

## 3. Tujuan & Non-Goals

### 3.1 Tujuan

1. Membangun pipeline batch yang dapat dijalankan ulang: ingest → HDFS → preprocessing → modeling → evaluasi → ekspor → dashboard.
2. Membandingkan Logistic Regression dan Naive Bayes secara adil (split data dan representasi fitur identik).
3. Mengukur nilai tambah tiap set fitur:
   - (a) judul saja,
   - (b) judul + deskripsi (requirements & responsibilities),
   - (c) semua atribut (teks + lokasi, jenis pekerjaan, pengalaman, pendidikan).
4. Menghasilkan insight: kategori termudah dan tersulit diprediksi, pasangan kategori yang sering tertukar, serta distribusi kategori menurut lokasi dan waktu.
5. Menyajikan hasil model dalam dashboard yang dapat dipahami pengguna non-teknis.

### 3.2 Non-Goals

- Pemrosesan real-time / streaming (pipeline bersifat batch).
- Serving API produksi atau aplikasi rekrutmen.
- Pendekatan deep learning berbasis transformer (di luar lingkup komputasi proyek).
- Random Forest (kurang efisien pada fitur teks sparse berdimensi tinggi).
- Penggunaan data pribadi pelamar (hanya teks dan atribut lowongan).

---

## 4. Pengguna & Use Case

| Pengguna | Kebutuhan | Cara dipenuhi |
|---|---|---|
| Dosen / penilai | Memverifikasi bahwa pipeline berjalan dan metodologi perbandingan adil | Repo reproducible, README, tabel hasil 6 run |
| Analis pasar kerja | Mengetahui sebaran kategori, lokasi, dan tren waktu | Dashboard Tableau |
| Tim rekrutmen / platform | Kategori konsisten untuk pencarian dan rekomendasi | Model klasifikasi + prediksi JobStreet |
| Peneliti / mahasiswa | Memahami kategori yang tumpang tindih | Confusion matrix + analisis pasangan kelas tertukar |

---

## 5. Lingkup

### 5.1 In Scope

- Dataset Glints (berlabel) sebagai data latih dan uji.
- Dataset JobStreet hasil scraping sendiri (tanpa label) sebagai data inferensi dan analisis pasar.
- Preprocessing teks dan fitur terstruktur dengan PySpark.
- TF-IDF, training, evaluasi, dan ekspor hasil.
- Dashboard Tableau Public.

### 5.2 Out of Scope

- Pelabelan manual JobStreet dalam skala besar.
- AutoML dan hyperparameter tuning yang sangat luas.
- Deployment model ke layanan online.
- Penanganan gambar/logo pada iklan lowongan.

---

## 6. Data

### 6.1 Sumber Data

| Sumber | Status | Format / Volume | Lisensi | Peran |
|---|---|---|---|---|
| Glints Job Scraping (Hugging Face: `alflax77/glints-job-scraping`) | Tersedia | CSV, 75.748 baris, 12 atribut, ±98,5 MB | MIT | Data berlabel → training + evaluasi |
| JobStreet Indonesia (`id.jobstreet.com`) | Raw sudah dikumpulkan, **2 file Excel besar belum diterima** | Excel (`.xlsx`), jumlah baris/kolom `TBD` | Data publik hasil scraping | Inferensi + analisis pasar (tanpa label) |

### 6.2 Skema Glints

| Kolom | Tipe | Peran |
|---|---|---|
| `job_title` | teks | Fitur teks |
| `job_requirements` | teks | Fitur teks |
| `job_responsibilities` | teks | Fitur teks |
| `location` | kategorikal | Fitur terstruktur |
| `job_type` | kategorikal | Fitur terstruktur |
| `experience_level` | kategorikal | Fitur terstruktur |
| `education_req` | kategorikal | Fitur terstruktur |
| `salary_range` | teks/kategorikal | Fitur opsional |
| `posted_date` | tanggal | Analisis tren (bukan fitur model) |
| `category_scraped` | kategorikal | **Target/label** |
| atribut lain | — | Didokumentasikan pada tahap profiling |

### 6.3 Skema JobStreet

Skema belum final. Setelah file diterima, dilakukan **profiling kolom** lalu **mapping eksplisit** ke skema kanonik Glints (lihat FR-11). Kolom yang tidak tersedia diisi *null* dan dilaporkan.

### 6.4 Keputusan Desain Terkait Data

1. **Label hanya dari Glints.** JobStreet tidak memiliki label kategori, sehingga tidak dipakai untuk evaluasi supervised. JobStreet dipakai untuk prediksi (transfer) dan insight.
2. **Konversi Excel ke Parquet.** Dua file Excel besar berisiko menyebabkan *out of memory* bila dibaca langsung. Konversi dilakukan secara streaming (mode `read_only`/chunk) atau melalui `spark-excel`, hasilnya disimpan sebagai Parquet di HDFS.
3. **Kebijakan duplikat.** Duplikat ditentukan berdasarkan teks lowongan yang dinormalisasi. Default: pertahankan satu baris per teks dengan label mayoritas, dan laporkan jumlah yang dibuang. Eksperimen sensitivitas (tanpa dedup) dicatat sebagai pembanding.
4. **Label ambigu.** Baris dengan teks identik namun kategori berbeda dicatat sebagai indikator tumpang tindih taksonomi, bukan dihapus diam-diam.
5. **PII.** Tidak ada data pelamar; hanya konten lowongan yang bersifat publik.

### 6.5 Isu Kualitas Data yang Harus Ditangani

- Duplikat lintas kategori.
- Label yang saling tumpang tindih.
- Ketidakseimbangan kelas (*class imbalance*).
- Campuran bahasa Indonesia dan Inggris.
- Nilai kosong pada kolom teks dan kategorikal.
- Kardinalitas tinggi pada `location`.

---

## 7. Arsitektur Sistem

### 7.1 Gambaran Umum

Sistem dirancang sebagai **pipeline batch lima tahap**: pengambilan data, penyimpanan, preprocessing, pemodelan, dan visualisasi. Pendekatan batch dipilih karena data dikumpulkan terlebih dahulu sebagai berkas, lalu disimpan sekaligus ke HDFS.

```mermaid
flowchart LR
    subgraph SRC["Sumber Data"]
        A1["Glints CSV<br/>75.748 baris (berlabel)"]
        A2["JobStreet Excel x2<br/>(tanpa label, TBD)"]
    end

    subgraph ING["1. Ingest"]
        B1["Validasi skema<br/>+ konversi ke Parquet"]
    end

    subgraph HDFS["2. HDFS (WSL)"]
        C1["/data/raw/glints"]
        C2["/data/raw/jobstreet"]
        C3["/data/processed"]
        C4["/data/features"]
    end

    subgraph PREP["3. Preprocessing (PySpark)"]
        D1["Dedup + null handling"]
        D2["Text cleaning<br/>case folding, hapus URL/emoji/simbol"]
        D3["Tokenisasi + stopwords ID/EN"]
        D4["TF-IDF<br/>CountVectorizer + IDF"]
        D5["OneHotEncoder<br/>fitur kategorikal"]
    end

    subgraph MODEL["4. Pemodelan (Spark MLlib)"]
        E1["Split 80:20<br/>seed tetap"]
        E2["Logistic Regression<br/>multinomial + regularisasi"]
        E3["Multinomial Naive Bayes"]
        E4["Evaluasi<br/>accuracy, P, R, weighted F1, CM"]
    end

    subgraph OUT["5. Ekspor & Visualisasi"]
        F1["/output/metrics"]
        F2["/output/predictions"]
        F3["/output/confusion"]
        G1["Tableau Public<br/>Dashboard hasil model"]
    end

    A1 --> B1
    A2 --> B1
    B1 --> C1
    B1 --> C2
    C1 --> D1
    C2 --> D1
    D1 --> C3
    C3 --> D2 --> D3 --> D4 --> C4
    C3 --> D5 --> C4
    C4 --> E1
    E1 --> E2
    E1 --> E3
    E2 --> E4
    E3 --> E4
    E4 --> F1
    E4 --> F2
    E4 --> F3
    F1 --> G1
    F2 --> G1
    F3 --> G1
```

### 7.2 Tech Stack

| Komponen | Teknologi | Catatan |
|---|---|---|
| Penyimpanan terdistribusi | Hadoop HDFS pada WSL | Standar ekosistem Hadoop, terintegrasi dengan Spark |
| Pemrosesan | Apache Spark / PySpark | Seluruh cleaning dan feature engineering |
| Pemodelan | Spark MLlib | `LogisticRegression`, `NaiveBayes`, `Pipeline` |
| Visualisasi | Tableau Public | Membaca CSV hasil ekspor |
| Bahasa | Python 3 | Versi dipin di README |
| Version control | Git | Kode ingest, preprocessing, modeling |

### 7.3 Struktur Direktori HDFS

```text
/data
├── raw
│   ├── glints/          # CSV asli dari Hugging Face
│   └── jobstreet/       # hasil konversi Excel -> Parquet
├── processed/           # data setelah dedup + cleaning
└── features/            # dataset fitur siap latih (3 set fitur)

/output
├── metrics/             # tabel metrik 6 run
├── predictions/         # prediksi data uji + JobStreet
└── confusion/           # confusion matrix per model
```

### 7.4 Alur Eksekusi

```text
ingest → clean → features → train/evaluate (6 run) → export → dashboard refresh
```

Seluruh konfigurasi (path HDFS, seed, hiperparameter, daftar kolom) diletakkan pada satu berkas konfigurasi agar pipeline dapat dijalankan ulang dengan satu perintah.

---

## 8. Functional Requirements

| ID | Requirement | Kriteria Terima |
|---|---|---|
| FR-01 | Ingest CSV Glints ke HDFS | Tabel Spark terbaca; jumlah baris sama dengan sumber |
| FR-02 | Konversi 2 file Excel JobStreet → Parquet di HDFS | Tidak OOM; jumlah baris sama dengan sumber; skema tercatat |
| FR-03 | Penghapusan duplikat dan penanganan nilai kosong | Laporan jumlah baris sebelum/sesudah; kebijakan terdokumentasi |
| FR-04 | Pembersihan teks: case folding, hapus tanda baca/simbol/emoji/URL, normalisasi spasi | Contoh before/after tercatat di log |
| FR-05 | Tokenisasi dan penghapusan stopwords bahasa Indonesia + Inggris | Daftar stopword disimpan di repo |
| FR-06 | Pembobotan TF-IDF (`CountVectorizer` + `IDF`) dengan `minDF`/`maxDF` terdokumentasi | Vektor sparse terbentuk; dimensi fitur tercatat |
| FR-07 | Tiga set fitur: judul; judul + deskripsi; semua atribut (teks + OneHotEncoder) | Tiga dataset fitur tersimpan di `/data/features` |
| FR-08 | Training Logistic Regression multinomial dengan regularisasi dan opsi `weightCol` | Model tersimpan dan dapat dimuat ulang |
| FR-09 | Training Multinomial Naive Bayes dengan parameter `smoothing` | Model tersimpan dan dapat dimuat ulang |
| FR-10 | Pembagian data latih/uji 80:20 dengan seed tetap dan stratifikasi | Split identik untuk seluruh run; dapat direproduksi |
| FR-11 | Penentuan skema JobStreet setelah file diterima (profiling + mapping kolom ke skema kanonik) | Dokumen mapping kolom disertakan |
| FR-12 | Prediksi JobStreet menggunakan model terbaik | Output prediksi + skor keyakinan per kelas |
| FR-13 | Evaluasi: accuracy, precision, recall, weighted F1, per-class F1, confusion matrix | Tabel hasil 6 run + confusion matrix tersedia |
| FR-14 | Ekspor metrik dan prediksi ke Parquet, lalu CSV tunggal untuk Tableau | Berkas terbaca di Tableau Public |
| FR-15 | Dashboard: distribusi kategori, perbandingan model, F1 per kategori, confusion matrix | Empat visualisasi wajib terpublish |
| FR-16 | Reproducibility: seed, versi tools, dan perintah eksekusi terdokumentasi | README lengkap dan pipeline berjalan dari nol |

---

## 9. Non-Functional Requirements

| Aspek | Kebutuhan |
|---|---|
| Skalabilitas | Tidak ada `collect()` data besar ke driver; agregasi dilakukan di Spark |
| Efisiensi | Hindari Python UDF bila fungsi bawaan Spark cukup (UDF memperlambat pipeline) |
| Portabilitas | Berjalan pada WSL + Hadoop + Spark dengan versi yang dipin di README |
| Reproducibility | Seed tetap, split tersimpan, konfigurasi terpusat |
| Keterbacaan | Kode modular per tahap (`ingest/`, `preprocess/`, `model/`, `export/`) |
| Batas sumber daya | Alokasi memori driver/executor ditetapkan pada `spark-submit` dan didokumentasikan |
| Waktu eksekusi | Target awal: seluruh pipeline selesai < 60 menit pada lingkungan proyek (`TBD` setelah data lengkap) |

---

## 10. Rencana Eksperimen

### 10.1 Matriks Eksperimen

Tiga set fitur × dua algoritma = **6 run**.

| Run | Set Fitur | Algoritma |
|---|---|---|
| R1 | Judul saja | Logistic Regression |
| R2 | Judul saja | Naive Bayes |
| R3 | Judul + deskripsi | Logistic Regression |
| R4 | Judul + deskripsi | Naive Bayes |
| R5 | Semua atribut | Logistic Regression |
| R6 | Semua atribut | Naive Bayes |

### 10.2 Konfigurasi

- Split: 80% latih / 20% uji, stratified, seed tetap.
- LR: grid `regParam`, `elasticNetParam`, `maxIter`; opsi `weightCol` untuk kelas tidak seimbang.
- NB: `smoothing` (default 1.0, diuji beberapa nilai).
- TF-IDF: `minDF`, `maxDF`, `numFeatures` dibatasi untuk mengendalikan dimensi.

### 10.3 Metrik

- Metrik utama: **weighted F1** (distribusi kelas tidak seimbang).
- Metrik pendukung: accuracy, precision, recall, macro F1, per-class F1.
- Confusion matrix untuk model terbaik.
- Analisis tambahan:
  - 10 pasangan kategori yang paling sering tertukar.
  - Kategori dengan F1 tertinggi dan terendah.
  - Distribusi kategori menurut `location` dan `posted_date` (bulanan).

---

## 11. Kriteria Penerimaan

1. Pipeline berjalan dari nol dengan satu perintah tanpa intervensi manual.
2. Enam run eksperimen selesai dan tercatat dalam satu tabel hasil.
3. Tersedia confusion matrix dan F1 per kelas untuk model terbaik.
4. Dashboard terpublish dan memuat empat visualisasi wajib.
5. README memuat cara menjalankan, versi tools, kebijakan dedup, dan definisi set fitur.
6. Model terbaik mencapai weighted F1 di atas ambang yang disepakati (`TBD`, usulan awal ≥ 0,65).

---

## 12. Deliverables

- Repositori kode: ingest, preprocessing, modeling, export.
- Dashboard Tableau Public (tautan disertakan di README).
- Laporan proyek.
- README (setup, cara jalan, versi tools).
- Dokumen mapping skema JobStreet.
- Tabel hasil 6 run + confusion matrix.

---

## 13. Risiko & Mitigasi

| Risiko | Dampak | Mitigasi |
|---|---|---|
| Dua file Excel besar tidak muat di memori | Konversi gagal | Streaming `read_only`/chunk atau `spark-excel` → Parquet |
| Skema JobStreet berbeda jauh dari Glints | Prediksi tidak akurat | Mapping kolom eksplisit + fallback kolom kosong |
| Duplikat lintas label | Evaluasi bias | Dedup + label mayoritas; eksperimen sensitivitas |
| Class imbalance ekstrem | Model condong ke kelas besar | `weightCol`, laporkan macro & weighted F1 |
| Label tumpang tindih | Plafon akurasi rendah | Analisis confusion matrix, dokumentasi ambiguitas |
| Vocabulary TF-IDF meledak | Memori & waktu training | `minDF`, `maxDF`, batas `numFeatures` |
| Proses scraping tidak terdokumentasi | Sulit direproduksi | Simpan skrip + tanggal + parameter scraping |

---

## 14. Asumsi & Hal yang Menunggu Data

Ditandai `TBD` sampai dua file Excel JobStreet diterima:

- Jumlah baris dan kolom JobStreet.
- Periode scraping dan tool yang dipakai (`requests`/`BeautifulSoup`/`Selenium`).
- Ketersediaan kolom kategori pada JobStreet (jika ada, dapat dipakai sebagai uji tambahan).
- Ambang weighted F1 final untuk kriteria penerimaan.
- Target waktu eksekusi pipeline pada data lengkap.

---

## 15. Lampiran — Istilah

| Istilah | Definisi |
|---|---|
| TF-IDF | Pembobotan kata berdasarkan frekuensi dalam dokumen dan kelangkaan lintas dokumen |
| Sparse | Vektor berdimensi tinggi dengan sebagian besar elemen bernilai nol |
| Weighted F1 | Rata-rata F1 per kelas yang dibobotkan berdasarkan jumlah sampel kelas |
| Confusion matrix | Tabel silang antara label sebenarnya dan label prediksi |
| Class imbalance | Kondisi ketika jumlah sampel antar kelas tidak seimbang |

---

## 17. Lampiran 17 — Rancangan Schema

Skema Glints di bawah **diverifikasi langsung** dari dataset Hugging Face (`alflax77/glints-job-scraping`), bukan asumsi. Dua belas kolom aslinya:

```text
job_title, company_name, location, job_type, experience_level,
education_req, salary_range, job_requirements, job_responsibilities,
posted_date, source_platform, category_scraped
```

Contoh nilai yang muncul: `job_type = FULL_TIME`, `education_req = HIGH_SCHOOL`, `experience_level = "0-1 years"`, `salary_range` sering `null`.

Schema dibagi menjadi **empat lapis** agar setiap tabel memiliki satu tanggung jawab dan dashboard tidak perlu mengolah ulang data mentah.

### 17.1 Lapis 0 — Raw

**`raw.glints`** — seluruh kolom bertipe `STRING`, tanpa transformasi, agar data asli tetap dapat diaudit.

| Kolom | Tipe | Catatan |
|---|---|---|
| `job_title` | string | |
| `company_name` | string | tidak dipakai sebagai fitur (berpotensi bocor ke kategori) |
| `location` | string | |
| `job_type` | string | enum mentah |
| `experience_level` | string | mis. `"0-1 years"` |
| `education_req` | string | enum mentah |
| `salary_range` | string | sering `null` |
| `job_requirements` | string | |
| `job_responsibilities` | string | |
| `posted_date` | string | di-parse menjadi date pada lapis 1 |
| `source_platform` | string | nilai konstan `glints` |
| `category_scraped` | string | **label target** |
| `_ingest_ts` | timestamp | metadata pipeline |
| `_source_file` | string | metadata pipeline |

**`raw.jobstreet`** — skema `TBD`. Setelah dua file Excel diterima: konversi ke Parquet, tambahkan `_ingest_ts` dan `_source_file`, lalu lakukan mapping kolom ke skema kanonik (FR-11). Kolom yang tidak tersedia diisi `null` dan dicatat pada dokumen mapping.

### 17.2 Lapis 1 — Clean / Kanonik

**`clean.jobs`** — satu tabel untuk kedua sumber, dibedakan oleh kolom `source`.

| Kolom | Tipe | Keterangan |
|---|---|---|
| `job_id` | string | Primary key, `sha2(source \| job_title \| company_name, 256)` |
| `source` | string | `glints` / `jobstreet` |
| `job_title` | string | teks asli |
| `company_name` | string | disimpan, **tidak** dipakai model |
| `location_raw` | string | |
| `location_norm` | string | lowercase, trim, kota saja |
| `job_type` | string | normalisasi: `full_time`, `part_time`, `contract`, `internship`, `freelance`, `unknown` |
| `experience_level` | string | normalisasi: `0-1`, `1-3`, `3-5`, `5+`, `unknown` |
| `education_req` | string | normalisasi: `high_school`, `diploma`, `bachelor`, `master`, `any`, `unknown` |
| `salary_min` | double | hasil parsing `salary_range` |
| `salary_max` | double | hasil parsing |
| `has_salary` | boolean | `salary_min IS NOT NULL` |
| `job_requirements` | string | teks asli |
| `job_responsibilities` | string | teks asli |
| `posted_date` | date | hasil `to_date()` |
| `posted_month` | date | `date_trunc('month', posted_date)` |
| `category_label` | string | dari `category_scraped`; `null` untuk JobStreet |
| `tokens_title` | array&lt;string&gt; | hasil tokenisasi judul |
| `tokens_desc` | array&lt;string&gt; | hasil tokenisasi requirements + responsibilities |
| `lang` | string | heuristik `id` / `en` / `mixed` |
| `is_duplicate` | boolean | penanda hasil dedup |
| `dup_group_id` | string | grup teks identik |

**Keputusan desain:**

- `company_name`, `salary_*`, `posted_date`, dan `source_platform` **bukan fitur model** karena berisiko kebocoran label atau tidak relevan. Kolom tersebut disimpan hanya untuk analisis.
- `job_id` dipakai sebagai kunci join ke seluruh tabel output sehingga split data latih/uji tidak pernah berubah antar-run.

### 17.3 Lapis 2 — Fitur

**`features.v_judul`**, **`features.v_judul_desc`**, **`features.v_semua`** — tiga set fitur sesuai PRD, masing-masing memiliki skema:

| Kolom | Tipe | Keterangan |
|---|---|---|
| `job_id` | string | FK ke `clean.jobs` |
| `label` | string | nama kategori |
| `label_idx` | double | hasil `StringIndexer` |
| `tfidf` | vector (sparse) | `CountVectorizer` → `IDF` |
| `structured` | vector | OneHotEncoder atribut kategorikal (`v_semua` saja) |
| `features` | vector | `VectorAssembler` final untuk MLlib |

Menyimpan `tfidf` dan `features` secara terpisah mempermudah audit: ketika hasil mencurigakan, dapat diketahui apakah masalahnya pada teks atau pada penggabungan fitur.

**`features.split`** — tabel split yang dibuat sekali dan dipakai seluruh enam run.

| Kolom | Tipe |
|---|---|
| `job_id` | string |
| `split` | string (`train` / `test`) |
| `seed` | int |
| `stratify_bucket` | int |

### 17.4 Lapis 3 — Output Eksperimen

**`out.metrics`** — satu baris per run (6 baris total).

| Kolom | Tipe |
|---|---|
| `run_id` | string (mis. `lr__judul__s42`) |
| `model` | string (`lr` / `nb`) |
| `feature_set` | string (`judul` / `judul_desc` / `semua`) |
| `accuracy` | double |
| `precision_w` | double |
| `recall_w` | double |
| `f1_weighted` | double |
| `f1_macro` | double |
| `train_rows` | long |
| `test_rows` | long |
| `duration_sec` | double |
| `params_json` | string |
| `model_path` | string |
| `trained_at` | timestamp |

Tabel output lainnya:

| Tabel | Kolom |
|---|---|
| `out.per_class_metrics` | `run_id, model, feature_set, category, precision, recall, f1, support` |
| `out.confusion` | `run_id, model, feature_set, actual, predicted, cnt` |
| `out.predictions_test` | `run_id, job_id, actual, predicted, confidence, prob_json` |
| `out.jobstreet_pred` | `run_id, job_id, job_title, predicted_category, confidence, predicted_at` |

`prob_json` menyimpan seluruh probabilitas kelas (bukan hanya nilai tertinggi) agar analisis prediksi "hampir salah" dapat dilakukan tanpa training ulang.

### 17.5 Lapis 4 — View Dashboard

View tipis di atas tabel output agar Tableau cukup membaca satu berkas per panel.

| View | Isi |
|---|---|
| `dash.v_category_dist` | jumlah dan persentase per kategori |
| `dash.v_monthly_trend` | tren bulanan per kategori |
| `dash.v_location_top3` | tiga lokasi teratas per kategori |
| `dash.v_model_compare` | enam run, F1 weighted, selisih LR−NB |
| `dash.v_per_class_f1` | F1 per kategori, LR vs NB |
| `dash.v_top_confusions` | sepuluh pasangan kelas paling sering tertukar |
| `dash.v_jobstreet_dist` | distribusi prediksi JobStreet vs label Glints |

### 17.6 DDL Ringkas (Spark SQL)

```sql
CREATE TABLE clean.jobs (
  job_id               STRING,
  source               STRING,
  job_title            STRING,
  company_name         STRING,
  location_raw         STRING,
  location_norm        STRING,
  job_type             STRING,
  experience_level     STRING,
  education_req        STRING,
  salary_min           DOUBLE,
  salary_max           DOUBLE,
  has_salary           BOOLEAN,
  job_requirements     STRING,
  job_responsibilities STRING,
  posted_date          DATE,
  posted_month         DATE,
  category_label       STRING,
  tokens_title         ARRAY<STRING>,
  tokens_desc          ARRAY<STRING>,
  lang                 STRING,
  is_duplicate         BOOLEAN,
  dup_group_id         STRING
)
USING PARQUET
PARTITIONED BY (source);

CREATE TABLE features.split (
  job_id           STRING,
  split            STRING,
  seed             INT,
  stratify_bucket  INT
)
USING PARQUET;

CREATE TABLE out.metrics (
  run_id       STRING,
  model        STRING,
  feature_set  STRING,
  accuracy     DOUBLE,
  precision_w  DOUBLE,
  recall_w     DOUBLE,
  f1_weighted  DOUBLE,
  f1_macro     DOUBLE,
  train_rows   BIGINT,
  test_rows    BIGINT,
  duration_sec DOUBLE,
  params_json  STRING,
  model_path   STRING,
  trained_at   TIMESTAMP
)
USING PARQUET;

CREATE TABLE out.confusion (
  run_id      STRING,
  model       STRING,
  feature_set STRING,
  actual      STRING,
  predicted   STRING,
  cnt         BIGINT
)
USING PARQUET;
```

### 17.7 Tiga Risiko Schema yang Harus Dihindari

1. **`company_name` masuk fitur.** Banyak perusahaan hanya muncul pada satu kategori sehingga model "menghafal" perusahaan, bukan belajar dari teks. Akurasi terlihat tinggi tetapi tidak generalisasi.
2. **`job_id` tidak stabil.** Jika ID digenerate ulang setiap run, perbandingan LR vs NB tidak lagi setara karena split data ikut berubah.
3. **`label` dan `label_idx` tidak disimpan.** `StringIndexer` memetakan kelas secara alfabetis; tanpa tabel pemetaan label, confusion matrix di dashboard tidak dapat dibaca manusia.
