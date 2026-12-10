# Panduan Produksi — Klasifikasi Lowongan Kerja dengan PySpark

Panduan implementasi berdasarkan `prd.md`. Kode di dokumen ini merupakan rancangan awal, belum dijalankan atau diuji pada dataset proyek.

## 1. Keputusan metodologi

- Kerjakan Glints sampai enam eksperimen selesai. JobStreet menyusul setelah berkas tersedia.
- Lakukan split setelah cleaning deterministik dan dedup, tetapi sebelum fitting fitur.
- Fit CountVectorizer, IDF, StringIndexer, dan OneHotEncoder hanya pada train.
- Gunakan validation atau cross-validation di dalam train untuk tuning dan memilih kandidat terbaik. Jangan memakai test untuk memilih parameter.
- Simpan split dan gunakan identik pada enam eksperimen.
- Default StringIndexer berdasarkan frekuensi, bukan alfabetis. Gunakan `stringOrderType="alphabetAsc"` untuk label dan simpan mapping.
- Gunakan `vocabSize` pada CountVectorizer. Parameter `numFeatures` digunakan oleh HashingTF.
- Buat ID stabil dari identitas lowongan yang memadai. Kombinasi sumber, judul, dan perusahaan saja dapat bentrok.
- Probabilitas tertinggi merupakan skor model, bukan jaminan prediksi benar atau probabilitas terkalibrasi.
- HDFS pseudo-distributed dan Spark local pada WSL adalah demonstrasi satu mesin, bukan cluster multi-mesin.

Alur:

```text
Raw → cleaning deterministik → dedup → split tersimpan
→ fit fitur pada train → transform train/test
→ train model → evaluasi → ekspor → dashboard
```

## 2. Setup lingkungan

Baseline versi yang disarankan, bukan klaim versi terbaru:

| Komponen | Versi |
|---|---|
| Python | 3.10 |
| Java | 11 |
| PySpark | 3.5.3 |
| Hadoop | 3.3.6 |
| Dashboard | Tableau Public di Windows |

Jalankan Python, Spark, dan Hadoop di WSL Ubuntu. Hindari mencampur Python Windows dengan Spark WSL.

Lokasi proyek dari WSL:

```bash
cd "/mnt/e/semester 7/big data/tugas akhir"
```

Struktur proyek yang akan dibuat:

```text
tugas akhir/
├── prd.md
├── produksi.md
├── README.md
├── requirements.txt
├── config/
│   ├── settings.json
│   ├── stopwords_id.txt
│   └── jobstreet_mapping.json
├── data/
│   └── incoming/
├── src/
│   ├── ingest.py
│   ├── preprocess.py
│   ├── split.py
│   ├── experiment.py
│   ├── predict.py
│   └── export.py
├── tests/
└── reports/
```

Verifikasi setelah instalasi:

```bash
java -version
python3 --version
spark-submit --version
hdfs dfs -ls /
```

Perintah di atas tidak memasang atau mengonfigurasi Hadoop. Sebelum melanjutkan, pastikan NameNode dan DataNode berjalan serta `fs.defaultFS` diketahui. Contoh berikut memakai `hdfs://localhost:9000`; ganti jika konfigurasi berbeda.

**Kriteria selesai:** Spark dapat menjalankan job kecil dan membaca serta menulis HDFS.

## 3. Profiling Glints

Unduh dataset `alflax77/glints-job-scraping` dari Hugging Face. Verifikasi jumlah baris, skema, dan lisensi berdasarkan berkas sebenarnya.

Catat:

- Jumlah baris dan kolom.
- Nama kolom dan tipe data.
- Nilai kosong.
- Jumlah kelas dan distribusinya.
- Duplikat teks.
- Teks identik dengan label berbeda.
- Format tanggal.

Contoh pembacaan CSV pada SparkSession bernama `spark`:

```python
raw = (
    spark.read
    .option("header", True)
    .option("multiLine", True)
    .option("escape", '"')
    .csv("hdfs://localhost:9000/data/raw/glints/*.csv")
)

raw.printSchema()
print("Jumlah baris:", raw.count())

raw.groupBy("category_scraped").count().orderBy(
    "count", ascending=False
).show(100, truncate=False)
```

Sesuaikan delimiter, encoding, dan escape berdasarkan file sumber. Periksa baris rusak dan cocokkan jumlah baris logis, bukan jumlah baris fisik CSV multiline.

**Kriteria selesai:** laporan kualitas data tersedia dan jumlah baris ingest cocok dengan sumber.

## 4. Cleaning dan dedup

Urutan:

1. Pertahankan teks asli untuk audit.
2. Pisahkan baris Glints dengan label kosong atau tidak valid ke laporan penolakan.
3. Isi teks kosong dengan string kosong.
4. Normalisasi istilah seperti `C++` dan `C#` sebelum menghapus simbol.
5. Lakukan lowercase, hapus URL, tag HTML, simbol, dan spasi berlebih.
6. Gabungkan judul, requirements, dan responsibilities sebagai identitas teks duplikat.
7. Hitung hash teks normal dengan serialisasi kolom yang tidak ambigu.
8. Kelompokkan duplikat per sumber.
9. Untuk Glints, pilih label mayoritas. Jika seri, gunakan urutan alfabetis.
10. Pilih baris representatif dengan aturan deterministik, bukan `dropDuplicates` tanpa urutan.
11. Simpan laporan konflik dan jumlah baris sebelum/sesudah dedup.
12. Buat `job_id` stabil dan periksa keunikannya.

Contoh fungsi cleaning:

```python
from pyspark.sql import functions as F


def clean_text(column):
    text = F.lower(F.coalesce(column, F.lit("")))
    text = F.regexp_replace(text, r"https?://\S+|www\.\S+", " ")
    text = F.regexp_replace(text, r"<[^>]+>", " ")
    text = F.regexp_replace(text, r"[^\p{L}\p{N}\s]", " ")
    return F.trim(F.regexp_replace(text, r"\s+", " "))
```

Fungsi tersebut belum menangani entitas HTML dan istilah teknis bersimbol. Tambahkan normalisasi yang terdokumentasi. Jangan memakai kolom perusahaan, gaji, tanggal, atau label sebagai fitur teks.

**Kriteria selesai:** Parquet bersih, laporan dedup, dan contoh before/after tersedia.

## 5. Split stratified yang dapat diulang

Buat split sekali berdasarkan kategori. Gunakan sekitar 80% train dan 20% test. Untuk kelas minimal dua baris, pertahankan setidaknya satu baris pada masing-masing split.

Kelas singleton ditempatkan pada train dalam contoh berikut. Laporkan bahwa kelas tersebut tidak memiliki dukungan test.

Kode mengasumsikan `clean_glints` sudah bersih, terdeduplikasi, memiliki label valid, dan `job_id` unik.

```python
from pyspark.sql import Window
from pyspark.sql import functions as F

seed = 42

order_window = Window.partitionBy("category_label").orderBy(
    F.xxhash64("job_id", F.lit(seed)),
    F.col("job_id"),
)
class_window = Window.partitionBy("category_label")

split = (
    clean_glints
    .withColumn("_rank", F.row_number().over(order_window))
    .withColumn("_class_size", F.count("*").over(class_window))
    .withColumn(
        "_train_size",
        F.when(F.col("_class_size") == 1, F.lit(1)).otherwise(
            F.least(
                F.col("_class_size") - 1,
                F.greatest(
                    F.lit(1),
                    F.floor(F.col("_class_size") * F.lit(0.8)),
                ),
            )
        ),
    )
    .withColumn(
        "split",
        F.when(F.col("_rank") <= F.col("_train_size"), "train")
        .otherwise("test"),
    )
    .withColumn("seed", F.lit(seed))
)

split.select("job_id", "split", "seed").write.mode("errorifexists").parquet(
    "hdfs://localhost:9000/data/splits/glints"
)
```

Gabungkan tabel split dengan data bersih dan simpan sebagai:

```text
hdfs://localhost:9000/data/processed/glints_split
```

**Kriteria selesai:** tidak ada ID atau grup duplikat yang muncul pada kedua split. Distribusi kelas dan kebijakan singleton tercatat.

## 6. Enam eksperimen baseline

| Run | Fitur | Algoritma |
|---|---|---|
| R1 | Judul | Logistic Regression |
| R2 | Judul | Multinomial Naive Bayes |
| R3 | Judul dan deskripsi | Logistic Regression |
| R4 | Judul dan deskripsi | Multinomial Naive Bayes |
| R5 | Teks dan atribut terstruktur | Logistic Regression |
| R6 | Teks dan atribut terstruktur | Multinomial Naive Bayes |

Mulai dengan parameter tetap. Tuning terbatas dilakukan setelah baseline berjalan, hanya memakai validation atau cross-validation pada train.

### 6.1 Rancangan `src/experiment.py`

Kode ini merupakan baseline, bukan implementasi lengkap seluruh requirement PRD.

Prasyarat kolom input Parquet:

```text
job_id, category_label, split,
title_clean, requirements_clean, responsibilities_clean,
location_norm, job_type, experience_level, education_req
```

`split` berisi `train` atau `test`. Semua data sudah terdeduplikasi. Berkas stopword Indonesia tersedia secara lokal pada mesin pengirim job.

```python
import argparse
import json
import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, NaiveBayes
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import (
    CountVectorizer,
    IDF,
    OneHotEncoder,
    RegexTokenizer,
    StopWordsRemover,
    StringIndexer,
    VectorAssembler,
)
from pyspark.sql import SparkSession, functions as F


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stopwords-id", required=True)
    args = parser.parse_args()

    spark = SparkSession.builder.appName("job-classification").getOrCreate()

    data = spark.read.parquet(args.input)
    train = data.filter(F.col("split") == "train").cache()
    test = data.filter(F.col("split") == "test").cache()

    train_rows = train.count()
    test_rows = test.count()

    if train_rows == 0 or test_rows == 0:
        raise ValueError("Train dan test harus sama-sama berisi data.")

    label_model = StringIndexer(
        inputCol="category_label",
        outputCol="label",
        stringOrderType="alphabetAsc",
        handleInvalid="error",
    ).fit(train)

    if len(label_model.labels) < 2:
        raise ValueError("Training membutuhkan minimal dua kategori.")

    label_model.write().save(f"{args.output}/label_indexer")

    spark.createDataFrame(
        [(float(i), label) for i, label in enumerate(label_model.labels)],
        ["label", "category"],
    ).write.parquet(f"{args.output}/label_mapping")

    train_labeled = label_model.transform(train)
    test_labeled = label_model.transform(test)

    with open(args.stopwords_id, encoding="utf-8") as file:
        stopwords_id = [
            line.strip().lower()
            for line in file
            if line.strip() and not line.lstrip().startswith("#")
        ]

    stopwords = sorted(set(
        StopWordsRemover.loadDefaultStopWords("english") + stopwords_id
    ))

    categorical_columns = [
        "location_norm",
        "job_type",
        "experience_level",
        "education_req",
    ]

    results = []

    for feature_set in ["judul", "judul_desc", "semua"]:
        text_columns = ["title_clean"]

        if feature_set != "judul":
            text_columns += [
                "requirements_clean",
                "responsibilities_clean",
            ]

        def prepare(frame):
            return (
                frame.fillna("unknown", subset=categorical_columns)
                .withColumn(
                    "model_text",
                    F.concat_ws(" ", *[
                        F.coalesce(F.col(name), F.lit(""))
                        for name in text_columns
                    ]),
                )
            )

        stages = [
            RegexTokenizer(
                inputCol="model_text",
                outputCol="tokens",
                pattern=r"\s+",
                minTokenLength=1,
            ),
            StopWordsRemover(
                inputCol="tokens",
                outputCol="filtered_tokens",
                stopWords=stopwords,
            ),
            CountVectorizer(
                inputCol="filtered_tokens",
                outputCol="term_frequency",
                vocabSize=50000,
                minDF=2.0,
                maxDF=1.0,
            ),
            IDF(
                inputCol="term_frequency",
                outputCol="tfidf",
            ),
        ]

        feature_columns = ["tfidf"]

        if feature_set == "semua":
            indexed_columns = [f"{name}_idx" for name in categorical_columns]
            encoded_columns = [f"{name}_ohe" for name in categorical_columns]

            stages.append(StringIndexer(
                inputCols=categorical_columns,
                outputCols=indexed_columns,
                handleInvalid="keep",
            ))
            stages.append(OneHotEncoder(
                inputCols=indexed_columns,
                outputCols=encoded_columns,
                dropLast=False,
                handleInvalid="keep",
            ))

            feature_columns += encoded_columns

        stages.append(VectorAssembler(
            inputCols=feature_columns,
            outputCol="features",
        ))

        feature_model = Pipeline(stages=stages).fit(prepare(train_labeled))
        feature_model.write().save(
            f"{args.output}/feature_models/{feature_set}"
        )

        train_features = feature_model.transform(
            prepare(train_labeled)
        ).cache()
        test_features = feature_model.transform(
            prepare(test_labeled)
        ).cache()

        train_features.write.parquet(
            f"{args.output}/features/{feature_set}/train"
        )
        test_features.write.parquet(
            f"{args.output}/features/{feature_set}/test"
        )

        algorithms = {
            "lr": LogisticRegression(
                family="multinomial",
                maxIter=100,
                regParam=0.1,
                elasticNetParam=0.0,
            ),
            "nb": NaiveBayes(
                modelType="multinomial",
                smoothing=1.0,
            ),
        }

        for name, estimator in algorithms.items():
            run_id = f"{name}__{feature_set}__s42"
            started = time.perf_counter()

            model = estimator.fit(train_features)
            model_path = f"{args.output}/models/{run_id}"
            model.write().save(model_path)

            predictions = model.transform(test_features).cache()
            predictions.count()

            row = {
                "run_id": run_id,
                "model": name,
                "feature_set": feature_set,
                "train_rows": train_rows,
                "test_rows": test_rows,
                "model_path": model_path,
                "params_json": json.dumps({
                    p.name: value
                    for p, value in estimator.extractParamMap().items()
                }, default=str),
            }

            for metric, output_name in [
                ("accuracy", "accuracy"),
                ("weightedPrecision", "precision_w"),
                ("weightedRecall", "recall_w"),
                ("f1", "f1_weighted"),
            ]:
                evaluator = MulticlassClassificationEvaluator(
                    labelCol="label",
                    predictionCol="prediction",
                    metricName=metric,
                )
                row[output_name] = evaluator.evaluate(predictions)

            row["duration_sec"] = time.perf_counter() - started
            results.append(row)

            predictions.select(
                "job_id",
                "label",
                "prediction",
                "probability",
            ).write.parquet(f"{args.output}/predictions/{run_id}")

            predictions.groupBy(
                "label", "prediction"
            ).count().write.parquet(
                f"{args.output}/confusion/{run_id}"
            )

            predictions.unpersist()

        train_features.unpersist()
        test_features.unpersist()

    spark.createDataFrame(results).write.parquet(
        f"{args.output}/metrics"
    )

    train.unpersist()
    test.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
```

Catatan parameter: pada CountVectorizer Spark, nilai `maxDF=1.0` berarti proporsi 100% dokumen. Nilai lebih besar dari 1 berarti jumlah dokumen absolut.

Contoh eksekusi setelah file Python dan input tersedia:

```bash
spark-submit \
  --master 'local[2]' \
  --driver-memory 2g \
  src/experiment.py \
  --input hdfs://localhost:9000/data/processed/glints_split \
  --output hdfs://localhost:9000/output/baseline_v1 \
  --stopwords-id config/stopwords_id.txt
```

Alokasi `2g` adalah titik awal. Sesuaikan RAM dan dimensi fitur. Kode tidak menggunakan overwrite; pakai path run baru agar hasil lama tidak tertimpa.

`run_id` contoh memakai seed 42. Saat konfigurasi dipusatkan, ambil seed dari konfigurasi agar nama run dan split selalu sesuai.

Durasi contoh mencakup training, penyimpanan classifier, prediksi, dan evaluasi. Durasi belum mencakup fitting fitur dan ekspor prediksi. Pisahkan timing tiap tahap pada implementasi final.

## 7. Evaluasi lanjutan

Hitung metrik per kelas dari confusion matrix:

```text
TP = actual = kategori dan predicted = kategori
FP = actual ≠ kategori dan predicted = kategori
FN = actual = kategori dan predicted ≠ kategori

precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 × precision × recall / (precision + recall)

macro F1 = rata-rata F1 seluruh kelas yang ditetapkan dalam evaluasi
```

Jika penyebut nol, tetapkan hasil nol dan dokumentasikan. Nyatakan apakah macro F1 mencakup semua label train atau hanya label dengan dukungan test. Laporkan kelas tanpa dukungan test secara terpisah.

Simpan:

```text
metrics.parquet
per_class_metrics.parquet
confusion.parquet
predictions_test.parquet
label_mapping.parquet
```

Gabungkan indeks aktual dan prediksi ke `label_mapping` agar dashboard menampilkan nama kategori.

Gunakan weighted F1 sebagai metrik utama, tetapi sertakan macro F1 supaya performa kelas kecil terlihat. Target weighted F1 ≥ 0,65 masih usulan, bukan hasil atau jaminan.

Untuk tuning, bagi train menjadi inner-train dan validation atau gunakan cross-validation. Fit ulang seluruh transformasi yang belajar pada inner-train setiap fold. Setelah konfigurasi dipilih, refit pada seluruh train lalu evaluasi test satu kali.

## 8. Inferensi JobStreet

Setelah dua Excel diterima:

1. Profilkan masing-masing file dan sheet yang relevan.
2. Dokumentasikan mapping kolom ke skema kanonik.
3. Baca dengan `openpyxl` memakai `read_only=True`.
4. Tulis batch Parquet dengan skema tetap; jangan menampung seluruh workbook ke list atau pandas.
5. Cocokkan jumlah baris sumber dan hasil konversi.
6. Unggah Parquet ke HDFS.
7. Terapkan cleaning yang sama dengan Glints.
8. Muat feature model tersimpan milik set fitur terpilih.
9. Terapkan penyiapan `model_text` dan kolom kategorikal yang sama seperti training.
10. Muat classifier terpilih dan lakukan prediksi tanpa `.fit()` ulang.
11. Konversi vektor probabilitas menjadi array melalui `pyspark.ml.functions.vector_to_array`.
12. Petakan urutan probabilitas ke tabel label, lalu simpan probabilitas per nama kategori.

Keluaran minimum:

```text
job_id
job_title
location_norm
posted_month
predicted_category
confidence
prob_json
run_id
predicted_at
```

Laporkan kolom hilang dan kategori terstruktur yang belum pernah terlihat saat training. Jangan menebak mapping sebelum melihat file.

Distribusi prediksi JobStreet bukan bukti akurasi. Evaluasi akurasi JobStreet membutuhkan label pembanding yang valid.

## 9. Ekspor dan dashboard Tableau

Empat panel wajib:

1. Perbandingan weighted F1 enam run.
2. F1 per kategori.
3. Confusion matrix dengan nama kategori.
4. Distribusi kategori, dengan label Glints dan prediksi JobStreet dibedakan jelas.

Panel tambahan:

- Tren bulanan.
- Lokasi teratas per kategori.
- Sepuluh pasangan kategori paling sering tertukar.
- Filter model dan set fitur.

Ekspor tabel agregat kecil sebagai CSV:

```python
metrics = spark.read.parquet(
    "hdfs://localhost:9000/output/baseline_v1/metrics"
)

metrics.coalesce(1).write.mode("errorifexists").option(
    "header", True
).csv("hdfs://localhost:9000/output/tableau/metrics")
```

Spark menghasilkan folder berisi `part-*.csv`, bukan langsung `metrics.csv`. Salin part CSV ke Windows dan beri nama sesuai panel. Gunakan `coalesce(1)` hanya untuk output kecil.

Tableau Public memublikasikan data yang disertakan. Tinjau konten lowongan, kontak pribadi, dan hak distribusi sebelum mengunggah. Utamakan tabel agregat dan hindari publikasi deskripsi mentah.

## 10. Pengujian wajib

- Jumlah baris ingest sesuai sumber.
- Kolom wajib tersedia.
- Tidak ada label kosong pada data supervised.
- `job_id` unik dan stabil.
- Tidak ada grup duplikat melintasi train dan test.
- Split sama untuk seluruh eksperimen.
- Vocabulary hanya belajar dari train.
- Fitur NB tidak negatif.
- Mapping label tersimpan dan dapat dimuat ulang.
- Classifier dan feature model dapat dimuat ulang.
- Prediksi sebelum dan sesudah reload sama pada sampel tetap.
- Jumlah prediksi sesuai baris input yang diterima.
- Ekspor dashboard bisa dibaca Tableau.

## 11. Bagian yang belum dicakup kode baseline

- Instalasi dan konfigurasi WSL, Hadoop, dan Spark.
- Pengunduhan data dan ingest lengkap.
- Normalisasi skema dan atribut terstruktur.
- Dedup mayoritas beserta laporan konflik.
- Implementasi ID stabil.
- Penyimpanan split terintegrasi.
- Macro F1 dan metrik per kelas.
- Confidence dan probabilitas dengan nama kelas.
- Konversi Excel streaming.
- Inferensi JobStreet.
- Ekspor seluruh panel dashboard.
- Konfigurasi terpusat, logging, dan penanganan kegagalan.
- Pengujian otomatis dan orkestrasi satu perintah.

## 12. Urutan produksi

1. Setup dan verifikasi lingkungan.
2. Unduh serta profilkan Glints.
3. Cleaning, dedup, dan laporan konflik.
4. Buat split tersimpan.
5. Jalankan baseline enam eksperimen.
6. Lengkapi metrik, label mapping, dan analisis kesalahan.
7. Tuning terbatas pada validation, lalu kunci konfigurasi.
8. Evaluasi akhir pada test.
9. Konversi dan prediksi JobStreet setelah mapping tersedia.
10. Ekspor CSV dan buat Tableau.
11. Lengkapi README, laporan, versi tools, dan parameter.
12. Uji pipeline dari nol melalui satu perintah.

Prioritas pertama adalah tahap 1–4. Jangan menunggu JobStreet untuk mulai mengerjakan Glints.
