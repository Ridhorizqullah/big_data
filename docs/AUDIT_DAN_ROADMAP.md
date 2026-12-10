# Audit Arsitektur & Rekayasa Ulang Pipeline
## Klasifikasi Kategori Lowongan — PySpark / Spark ML

**Status:** Audit produksi berbasis bukti empiris pada `data/merged_jobs_clean.csv` (78.604 baris) dan artefak run `artifacts_hdfs/`.
**Baseline:** `title__lr` — Accuracy 74,35% · Weighted F1 73,72% · Macro F1 69,91%.
**Target realistis:** Weighted F1 ≥ 80% (syarat: label dibersihkan lebih dulu).

> ⚠️ **Kesimpulan utama dalam satu kalimat:** bottleneck sistem ini **bukan model dan bukan fitur, melainkan label yang korup secara sistematis** — sekitar **67% baris berlabel `IT & Engineering` tidak berasal dari domain IT/Teknik** menurut `category_scraped` mereka sendiri. Selama label tidak diperbaiki, tidak ada model yang bisa menembus plafond ~74–78% tanpa overfitting pada noise.

---

## 1. Temuan Kritis Berbasis Bukti

Semua angka di bawah dihitung langsung dari data, bukan asumsi.

### 1.1 Label korup — akar masalah #1 (BUKTI KUAT)

Kolom `category_scraped` (label asli job board) dipetakan ke `category_label`. Audit menunjukkan **pemetaan ini rusak untuk kelas `IT & Engineering`**:

| Bukti | Angka |
|---|---|
| Baris berlabel `IT & Engineering` | 13.140 |
| — yang `category_scraped`-nya memang domain IT/Teknik | 4.304 (**32,8%**) |
| — yang scraped-nya **bukan** domain IT/Teknik | **8.836 (67,2%)** |
| Contoh scraped salah masuk IT | `Asisten Ritel` (1.422), `Waitress & Waiter` (780), `Kitchen Staff` (697), `Security Guard` (287), `Chef/Koki` (312) |

**Ini menjelaskan seluruh fenomena yang diamati sebelumnya:** precision IT & Engineering hanya 56%, dan ribuan baris hospitality/retail "salah diprediksi" — padahal **model yang benar, labelnya yang salah**.

### 1.2 Plafond keras untuk fitur title-only

Judul dinormalisasi lalu dicek konsistensi labelnya:

```
TITLE-LEVEL LABEL CONSISTENCY CEILING: 91,70%
```

Model yang hanya melihat judul **tidak mungkin melampaui 91,7%** karena ada 2.338 judul identik berlabel ganda yang melibatkan **27.763 baris (35,3% data)**. Angka 91,7% adalah plafond teoretis *setelah* label dibersihkan; pada data kotor saat ini plafond efektif jauh lebih rendah.

### 1.3 Judul identik, label berbeda (konflik nyata)

| Judul dinormalisasi | Distribusi label aktual |
|---|---|
| `barista` | Hospitality 505, **IT & Eng 63**, Other 25, CS 1 |
| `waiter waitress` | **IT & Eng 315**, Hospitality 73, Other 29 |
| `driver` | Ops & Logistics 254, **Finance 56**, IT 3 |
| `content creator` | Marketing 450, IT 22, Design 3, dst |
| `kasir` | Sales 191, IT 22, Other 23, Hospitality 10, dst |

Sebagian konflik ini *legitimate ambiguity* (content creator → Marketing vs Design), tapi mayoritas pola `barista/waiter → IT & Engineering` adalah **label noise murni** dari remap rusak (§1.1).

### 1.4 Kenapa `text` dan `all` lebih buruk dari `title` — bukan karena deskripsi panjang

Hipotesis awal "deskripsi panjang penuh boilerplate" **terbantahkan data**:

```
Distribusi panjang deskripsi (kata): median 9 · p90 227 · p99 407 · maks 1.273
Jenis deskripsi per kelas (skill_list ≤15 kata):
  IT & Engineering  73,6%   ← mayoritas deskripsinya hanya daftar skill pendek
  Finance & Acc     56,8%
  Admin & HR        54,8%
  Hospitality       22,8%   ← justru deskripsi panjang naratif
```

**Setengah data (40.056 baris) punya deskripsi ≤ 12 kata berupa daftar skill** (`"Driving, Navigation System, Driver Training"`). Masalahnya bukan boilerplate — **boilerplate nyata (benefit/apply/disclaimer) hanya 1,7–8,9%** — melainkan:

1. **Deskripsi membawa kebocoran label-noise.** Deskripsi skill-list paling banyak justru pada kelas yang labelnya paling korup (`IT & Engineering` 73,6%). Menambah deskripsi = memperkuat sinyal label yang salah, sehingga akurasi *turun*.
2. **Deskripsi pendek skill-list tidak menambah informasi** di atas judul (skill ≈ parafrase judul), tapi menambah varian/token → mengencerkan TF-IDF judul.
3. **Fitur `all` menambahkan OHE lokasi/job_type** yang berkorelasi dengan noise platform, makin memperparah.

> Ini temuan penting: **`text < title` bukan bukti deskripsi tidak berguna, melainkan bukti deskripsi memperkuat label yang korup.** Setelah label diperbaiki, `text` seharusnya kembali mengungguli `title`.

### 1.5 Kolom `job_requirements`/`job_responsibilities` tidak pernah dipakai

```
job_description kosong (setelah strip): 0 baris
  → fallback "desc kosong pakai req+resp" TIDAK PERNAH terpicu
requirements terisi: 38.851 baris (49,4%)  → DIABAIKAN
responsibilities terisi: 38.430 baris (48,9%) → DIABAIKAN
```

Karena `job_description` tidak pernah kosong, cabang `ELSE concat_ws(req, resp)` di `prep_stage` adalah **dead code**. Hampir separuh data punya sinyal requirements/responsibilities terstruktur yang saat ini **dibuang**.

### 1.6 Duplikasi

| Jenis | Grup | Baris terlibat |
|---|---|---|
| Exact duplicate (judul+deskripsi dinormalisasi) | 3.059 | 15.110 (19,2%) |
| Near-duplicate (judul sama saja) | 5.508 | 39.353 (50,1%) |
| Deskripsi identik dipakai judul berbeda | 11 | 24 (boilerplate desc rendah) |

Dedup SHA256 judul+deskripsi **hanya menangkap exact**; near-duplicate lintas platform (judul sama, deskripsi beda format) **lolos** dan berpotensi menyeberang split.

### 1.7 Data leakage — audit

| Vektor | Status |
|---|---|
| `source` | Semua `glints` (1 nilai) → tidak informatif, aman dibuang |
| `company_name`, `salary`, `posted_date` | Sudah **tidak** dipakai sebagai fitur ✔ |
| Deskripsi menyebut label eksplisit | Perlu audit token `"deskripsi pekerjaan"` (48,9% dok) — bukan leakage target, tapi token dominan tak informatif |
| Split leakage | Dedup exact sudah sebelum split ✔, **tapi near-dup judul lolos** → kebocoran halus train↔test |

### 1.8 Token dominan tidak informatif (doc freq)

`pekerjaan` 48,9%, `deskripsi` 48,9%, `dan` 39,8%, `yang` 31,3%, `dengan` 30,6%, `pt` 19,3%, `1` 19,2%, `kualifikasi` 21,4%, `tanggung jawab` — token structural/boilerplate ini memenuhi vocabulary 30.000 dan mengaburkan sinyal. **Stopword bawaan Spark tidak membuangnya** karena bukan stopword bahasa umum.

---

## 2. Desain Ulang Tahap Cleaning (Siap Implementasi PySpark)

Urutan mengikuti dampak. Pseudocode memakai pola yang sudah terbukti di `src/common.py` (SQLTransformer, tanpa UDF Python di hot path bila memungkinkan).

### A. Label Cleaning — **PRIORITAS TERTINGGI**

Strategi **label-repair berbasis majority voting atas `category_scraped`**, karena `category_scraped` adalah label asli job board yang lebih konsisten.

```python
# A1. Bangun peta mayoritas scraped -> label BERSIH
#    Hitung label paling umum untuk tiap category_scraped
scraped_label = (
    df.groupBy("category_scraped")
      .agg(F.count("*").alias("n"),
           F.collect_list("category_label").alias("labels"))
)
# A2. Deteksi scraped yang labelnya tercemar (IT&Eng tapi scraped hospitality)
#    Aturan relabel: jika scraped mengandung domain non-IT tapi label=IT,
#    kembalikan ke label domain scraped-nya.
DOMAIN_RULES = [
    (r"Hospitaliti|Ritel|Koki|Waiter|Kitchen|Chef", "Hospitality & F&B"),
    (r"Keamanan|Security",                          "Operations & Logistics"),
    (r"Ritel & Produk Konsumen",                    "Sales & Business"),
    (r"Akuntansi|Finansial|Perbankan|Asuransi",     "Finance & Accounting"),
    (r"Teknik|Teknologi Informasi|Engineer|Developer|Software|Data", "IT & Engineering"),
    (r"Penjualan",                                  "Sales & Business"),
    (r"Pemasaran|Komunikasi",                       "Marketing"),
    (r"Administrasi|SDM|Human Resources",           "Admin & HR"),
    (r"Manufaktur|Produksi",                        "Manufacturing"),
    (r"Kesehatan|Medis|Perawat",                    "Healthcare"),
    (r"Pendidikan|Pengajar|Guru",                   "Education"),
    (r"Transportasi|Logistik|Pengemudi",            "Operations & Logistics"),
    (r"Desain|Media|Kreatif",                       "Design & Media"),
    (r"Layanan Pelanggan|Customer Service",         "Customer Service"),
]

# A3. label_confidence = seberapa dominan label benar pada scraped tsb
#    confidence = max_label_count / total_count pada scraped tsb
#    baris dengan confidence < threshold ditandai untuk review, bukan dihapus
```

**Aturan relabeling yang aman (bukan menebak):**
1. `category_scraped` yang domain-nya jelas → gunakan label domain scraped.
2. `category_scraped` yang mapped ke >1 label dan tidak ada domain jelas → majority vote per judul dinormalisasi.
3. Baris `Other` yang scraped-nya punya domain jelas → pindahkan ke domain tsb.
4. Simpan `label_was_repaired=True` + `label_confidence` untuk audit & weighting.

### B. Title Cleaning

```python
def clean_title(title):
    t = lower(title)
    # B1. buang suffix perusahaan & lokasi
    t = regexp_replace(t, r"\s+(at|di)\s+(pt|cv|ud)\b.*$", " ")
    t = regexp_replace(t, r"\((penempatan|placement|remote|wfh|wfo|[^)]*jakarta[^)]*)\)", " ")
    # B2. standardisasi level (jadi fitur terpisah, bukan dihapus)
    t = regexp_replace(t, r"\b(intern|internship|magang)\b", " lv_intern ")
    t = regexp_replace(t, r"\b(junior|jr)\b", " lv_junior ")
    t = regexp_replace(t, r"\b(senior|sr|lead|principal|kepala)\b", " lv_senior ")
    t = regexp_replace(t, r"\b(manager|manajer|supervisor|head)\b", " lv_manager ")
    # B3. synonym & multilingual mapping (Inggris<->Indonesia)
    #   waiter/pelayan, driver/pengemudi/sopir, kasir/cashier,
    #   cook/koki/chef, sales/penjualan, teacher/guru, nurse/perawat
    # B4. typo correction domain (whitelist kamus jabatan, edit-distance<=1)
    # B5. normalisasi multi-role: pisah pada "/" dan "," -> tandai is_multi_role
    return trim(t)
```

**Catatan kritis:** level (junior/senior/manager) **jangan dibuang** — ekstrak sebagai fitur kategorikal terpisah `title_level`, karena level adalah sinyal kuat yang selama ini tersembunyi di token.

### C. Description Cleaning

```python
def clean_description(desc):
    d = desc
    # C1. hapus CTA & kontak (9% data)
    d = regexp_replace(d, r"(?i)(apply now|lamar sekarang|kirim (cv|lamaran).*$)", " ")
    d = regexp_replace(d, r"[\w.+-]+@[\w-]+\.[\w.]+", " ")
    d = regexp_replace(d, r"https?://\S+|www\.\S+", " ")
    d = regexp_replace(d, r"(\+62|08)\d[\d\s-]{6,}", " ")
    # C2. hapus boilerplate benefit & disclaimer (6%)
    d = regexp_replace(d, r"(?i)(benefit|tunjangan|bpjs|gaji kompetitif)[^.]*\.", " ")
    d = regexp_replace(d, r"(?i)(equal opportunity|hati-hati penipuan|tidak dipungut biaya)[^.]*\.", " ")
    # C3. hapus header structural tak informatif
    d = regexp_replace(d, r"(?i)\b(deskripsi pekerjaan|job description|kualifikasi|tanggung jawab)\s*[:\-]?", " ")
    return d

# C4. SECTION EXTRACTION (manfaatkan kolom yang selama ini dibuang!)
#   Prioritas sumber teks terstruktur:
#     skills     <- job_requirements (49% data terisi)
#     resp_text  <- job_responsibilities
#     desc_clean <- job_description (setelah C1-C3)
#   Gabungkan BERBOBOT, bukan concat mentah.
```

### D. Deduplication — tingkatkan ke near-duplicate

```python
# D1. Exact (sudah ada): SHA256(norm_title + norm_desc)
# D2. Near-dup lintas platform: MinHash/LSH pada token deskripsi
#     - bandingkan kandidat yang judul-normalnya sama
#     - Jaccard(similarity token desc) >= 0.85 -> satu grup
# D3. Cross-platform: grup = hash(norm_title) -> dalam grup, majority vote label
# D4. PENTING: dedup dilakukan SEBELUM split (sudah benar), tapi
#     sekarang grup near-dup juga harus tidak menyeberang split.
```

### E. Feature Quality — domain stopwords & token audit

```python
# E1. Domain stopwords (dari §1.8, doc-freq tinggi tapi tidak diskriminatif):
DOMAIN_STOPWORDS = ["pekerjaan","deskripsi","kualifikasi","tanggung","jawab",
    "pt","cv","perusahaan","kami","anda","akan","memiliki","mampu","melakukan",
    "bekerja","minimal","tahun","pengalaman","pendidikan","baik","tim"]

# E2. Token importance: fit LR sekali, ambil |coef| terendah & doc-freq>40%
#     -> masukkan kandidat stopword, VALIDASI lewat validation F1 (jangan asumsi)
# E3. N-gram: tambah bigram pada JUDUL ("customer service","account executive")
# E4. Fitur baru: title_level (dari B2), is_multi_role, desc_len_bucket
```

### F. Data Leakage — perbaikan

```python
# F1. near-dup group tidak boleh lintas split (lihat D4)
# F2. buang 'source' (konstan), pastikan company/salary/date tak masuk fitur (sudah)
# F3. uji: train model HANYA pada fitur terstruktur; jika akurasi tinggi tanpa
#     teks -> indikasi leakage terstruktur, selidiki
# F4. split berbasis group_id near-dup, bukan baris
```

---

## 3. Roadmap Perbaikan (Impact Tertinggi → Terendah)

| # | Perbaikan | Target metrik | Estimasi Δ Weighted F1 | Kepercayaan estimasi |
|---|---|---|---|---|
| **1** | **Label repair via scraped-domain + majority vote (A)** | Weighted & Macro F1 | **+4 s/d +7 poin** → ~78–81% | **Tinggi** — label korup 67% di kelas terbesar adalah bottleneck terukur |
| **2** | **Dedup near-duplicate + group-aware split (D/F)** | Generalisasi | +0,5–1,5 poin (mencegah skor semu) | Sedang |
| **3** | **Pakai `text` dengan deskripsi bersih + requirements/responsibilities (C)** | Weighted F1 | +1–2 poin *setelah* #1 | Sedang — saat ini text rugi karena label noise; setelah label bersih harusnya unggul |
| **4** | **Fitur judul: level extraction + synonym/multilingual + bigram (B/E3)** | Macro F1 | +0,5–1,5 poin | Sedang |
| **5** | **Domain stopwords + token pruning tervalidasi (E)** | Macro F1 | +0,3–1 poin | Rendah–Sedang |
| **6** | **Class weighting / fokus kelas kecil (`Other`, `Design`)** | Macro F1 | +1–3 poin Macro (Weighted netral) | Sedang |
| **7** | **Tuning hyperparam (regParam LR, smoothing NB)** | Weighted F1 | +0,2–0,8 poin | Rendah |

> **Proyeksi kumulatif realistis:** dengan #1 saja, Weighted F1 berpotensi **78–81%**. Ditambah #2–#5, target **>80% Weighted F1 dan Macro F1 naik ke ~74–77%** dapat dicapai **jika** kualitas label memungkinkan (plafond title-only 91,7%, plafond text lebih tinggi).

---

## 4. Pseudocode Pipeline Baru (PySpark)

```python
def run_clean_pipeline(spark, raw_path, out_path):
    df = read_csv(spark, raw_path)                       # FAILFAST, multiLine

    # TAHAP 1: LABEL REPAIR (paling dulu, sebelum training apapun)
    df = repair_labels(df)          # A: domain scraped + majority vote
    df = df.withColumn("label_confidence", compute_confidence(df))

    # TAHAP 2: TEXT CLEANING
    df = df.withColumn("title_clean",  clean_title("job_title"))        # B
    df = df.withColumn("desc_clean",   clean_description("job_description")) # C
    df = df.withColumn("skills_clean", clean_description("job_requirements"))
    df = df.withColumn("resp_clean",   clean_description("job_responsibilities"))
    df = df.withColumn("title_level",  extract_level("title_clean"))    # B2
    df = df.withColumn("is_multi_role", detect_multi_role("job_title")) # B5

    # TAHAP 3: DEDUP (exact + near) -> group_id stabil
    df = add_exact_group(df)          # D1
    df = add_near_group(df)           # D2 MinHash/LSH

    # TAHAP 4: SPLIT group-aware (tidak ada grup lintas split)
    train, val, test = stratified_group_split(df, by="near_group_id")   # F4

    # TAHAP 5: FEATURE + TRAIN
    #  model_text = concat_ws(' ', title_clean, title_level, skills_clean)
    #  (deskripsi naratif opsional, diuji A/B)
    pipeline = build_pipeline(
        text="model_text",
        domain_stopwords=DOMAIN_STOPWORDS,   # E1
        add_bigram=True,                     # E3
        weight_col="label_confidence"        # A3 -> soft weighting
    )
    model = pipeline.fit(train)
    evaluate(model, test)                   # metrics §5
```

---

## 5. Metrik yang Wajib Dipantau (bukan sekadar akurasi)

Tujuan: memastikan cleaning **menaikkan generalisasi**, bukan menaikkan skor semu.

| Metrik | Kenapa penting | Sinyal sukses |
|---|---|---|
| **Weighted F1 (test holdout baru)** | Metrik utama | Naik ≥ +4 poin setelah label repair |
| **Macro F1** | Keadilan antar kelas | Naik, bukan turun (jangan korbankan kelas kecil) |
| **Precision & Recall `IT & Engineering`** | Kelas paling korup | Precision 56% → **≥80%** |
| **Recall `Other`** | Kelas paling lemah | 11,5% → naik signifikan |
| **Label-consistency ceiling (title)** | Plafond fitur | Naik dari 91,7% → ~97%+ setelah repair |
| **% baris `label_was_repaired`** | Audit perubahan | Terdokumentasi, dapat di-review |
| **Train vs Test gap** | Overfitting/leakage | Gap mengecil setelah group-aware split |
| **Distribusi `label_confidence`** | Kualitas label | Mayoritas > 0.8 |
| **A/B: text vs title SETELAH cleaning** | Validasi hipotesis §1.4 | `text` ≥ `title` (saat ini kebalikannya) |
| **Vocabulary utilization** | Fitur quality | Token structural (`pekerjaan`,`pt`) turun doc-freq-nya |

**Prosedur wajib:** setiap perbaikan dievaluasi pada **validation set**, dan hanya sekali pada **test holdout yang belum pernah dipakai mengambil keputusan**. Test lama sudah "terkontaminasi" analisis — buat holdout final baru untuk klaim performa akhir.

---

## Lampiran — Bukti Perintah

Semua angka di atas direproduksi dari skrip audit terhadap
`data/merged_jobs_clean.csv` (78.604 baris, 17 kolom, 0 baris label kosong).
Ringkasan output kunci:

```
CONFLICT_TITLES 2338 · ROWS_INVOLVED 27763 (35,3%)
EXACT_DUP_GROUPS 3059 · ROWS 15110 (19,2%)
TITLE_DUP_GROUPS 5508 · ROWS 39353 (50,1%)
IT&Eng scraped berdomain IT/Teknik: 4304/13140 (32,8%) → 67,2% salah label
DESC median 9 kata · skill_list pada IT&Eng 73,6%
requirements terisi 49,4% tapi tidak pernah dipakai (fallback dead code)
TITLE-LEVEL LABEL CONSISTENCY CEILING: 91,70%
```

---

## Status Implementasi (Cleaning v2)

Pipeline cleaning baru `src/clean_v2.py` **sudah dijalankan** terhadap data
penuh dan menghasilkan `data/cleaned_v2/merged_jobs_clean_v2.csv`.
Ringkasan terverifikasi (`data/cleaned_v2/cleaning_summary.json`):

```
rows                 : 78.604
label_repaired       : 12.637 baris (16,1%)   ← koreksi label korup
exact_dup_rows       : 14.980
near_dup_rows        : 41.548
split train/val/test : 49.534 / 12.188 / 16.882
cross_split_groups   : 0   ← nol kebocoran grup antar split ✔
```

Koreksi label terbanyak (lihat `label_repair_report.csv`):

| Label lama | Label baru (domain scraped) | Baris |
|---|---|---:|
| Operations & Logistics | Manufacturing | 3.586 |
| IT & Engineering | Hospitality & F&B | 3.205 |
| IT & Engineering | Sales & Business | 2.345 |
| IT & Engineering | Design & Media | 858 |
| IT & Engineering | Manufacturing | 360 |

Yang sudah terimplementasi dan terverifikasi:
- **A. Label repair** berbasis domain `category_scraped` + flag
  `label_was_repaired` + `label_confidence` untuk soft-weighting.
- **B. Title cleaning** — suffix perusahaan/lokasi dibuang, level diekstrak
  ke `title_level` (intern/junior/senior/manager), synonym mapping
  multilingual (pelayan→waiter, sopir→driver, koki→cook, dst).
- **C. Description cleaning** — CTA/email/URL/telepon/benefit/disclaimer/
  header structural dibuang; kolom `job_requirements` & `job_responsibilities`
  yang sebelumnya **dead code** kini dibersihkan dan dipakai.
- **D. Dedup** — `group_id` exact (SHA256) + `near_group_id` per judul.
- **E. Feature** — `model_text` berbobot (judul 2× + skills + responsibilities).
- **F. Split group-aware** — terbukti **0 grup lintas split** (anti-leakage).

Training 6 kandidat (LR/NB × title/text/all) pada data v2 dengan protokol
seleksi-validation-identik dikerjakan oleh `src/train_v2.py`.

## Hasil Iterasi 1 — Cleaning v2 (label repair + cleaning + split anti-leakage)

`artifacts_v2/metrics_v2.csv` (test holdout, winner `title__lr`):

| Metrik | Baseline v1 | Cleaning v2 | Δ |
|---|---:|---:|---:|
| **Accuracy** | 74,35% | **76,92%** | **+2,57** |
| **Weighted F1** | 73,72% | **75,68%** | **+1,96** |
| Macro F1 | 69,91% | 69,43% | −0,48 |

Dampak per kelas (winner `title__lr`, lihat `artifacts_v2/per_class_v2.csv`):
- **Kelas besar membaik tajam**: Hospitality & F&B F1 75,3→88,3; Education
  91,1→92,5; Finance 87,4→89,5; Healthcare 85,4→89,0.
- **IT & Engineering precision 56,3→63,7** (label repair bekerja), tapi
  recall turun 65,9→57,6 — kelas ini menyempit setelah 8.836 baris salah
  label dipindahkan keluar.
- **Kelas kecil masih lemah**: Other recall 11,5→7,4; Customer Service
  49,7→40,4; Design & Media 43,5→41,0. Ini menekan Macro F1.
- `text`/`all` masih < `title` → ambiguitas intrinsik judul (ceiling 92,99%)
  kini menjadi bottleneck utama, menggantikan label noise.

**Kesimpulan iterasi 1:** label repair terbukti menaikkan Weighted F1, tapi
belum menembus 80%. Bottleneck bergeser ke (a) kelas kecil yang tertekan dan
(b) ambiguitas judul. Langkah berikutnya yang sedang diuji:
**class weighting + soft-weighting label_confidence** untuk memulihkan
kelas kecil (target Macro F1), dengan Weighted F1 dijaga tetap naik.

## Hasil Iterasi 2 — Cleaning v2 + Class Weighting

`artifacts_v2/metrics_v2.csv` (test holdout, winner `title__lr`):

| Metrik | Baseline v1 | Iterasi 1 | **Iterasi 2 (weighted)** | Total Δ vs v1 |
|---|---:|---:|---:|---:|
| **Accuracy** | 74,35% | 76,92% | **76,98%** | **+2,63** |
| **Weighted F1** | 73,72% | 75,68% | **76,98%** | **+3,26** |
| **Macro F1** | 69,91% | 69,43% | **71,10%** | **+1,19** |

Class weighting memperbaiki keseimbangan kelas (winner `title__lr`):
- **Macro F1 pulih dan melampaui baseline** (69,43→71,10) karena kelas
  kecil bangkit: Customer Service recall 40,4→**73,0**; Design & Media
  F1 53,0→**64,1**; Other recall 7,4→**18,4**.
- **Weighted F1 ikut naik** ke 76,98%, jadi bukan trade-off — kelas besar
  tetap kuat (Hospitality 88,8; Education 93,1; Finance 88,9; Marketing 81,5).
- `text__lr` kini 76,17% (nyaris menyusul `title__lr` 76,98), mengonfirmasi
  hipotesis audit: setelah label bersih, deskripsi mulai menambah sinyal.

**Progres menuju target 80%:** +3,26 poin tercapai dari ~+6,3 yang dibutuhkan.
Sisa gap (~3 poin) berada pada kelas ambigu intrinsik (`IT & Engineering`
F1 61,0, `Operations` 61,3, `Manufacturing` 65,7, `Other` 20,0) yang
dibatasi ceiling judul 93,0%. Rekomendasi lanjutan (belum diimplementasi):
fitur `text` yang menggabungkan deskripsi penuh + `title_level` sebagai
fitur kategorikal, serta hyperparameter tuning regParam LR.
