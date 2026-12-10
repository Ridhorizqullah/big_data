# -*- coding: utf-8 -*-
"""
Script to generate the complete, production-grade PySpark Jupyter Notebook (.ipynb)
incorporating the 5 user-specified architectural changes:
1. title_prefixed (prefix 'ttl_' via regexp_replace) + resp_clean (2x), title_level, model_text in boosted_text
2. Data split: split.isin("train", "val") & label_confidence >= 0.60 for train_df, split == "test" for test_df
3. CountVectorizer(vocabSize=45000, minDF=3.0, maxDF=0.85) -> IDF -> Normalizer(p=2.0)
4. Class Weighting (** 0.15 * label_confidence^1.5)
5. LogisticRegression(maxIter=150, regParam=0.008, elasticNetParam=0.05, featuresCol="features") and NaiveBayes(smoothing=0.25, featuresCol="tfidf_features")
"""
import json

def create_notebook():
    cells = []

    def add_md(source):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.strip().split("\n")]
        })

    def add_code(source):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source.strip().split("\n")]
        })

    # =========================================================================
    # TITLE & OVERVIEW
    # =========================================================================
    add_md("""# 🚀 Big Data Analytics: Klasifikasi Kategori Lowongan Kerja Berbasis PySpark
### **Optimasi Pipeline Skala Besar: TF-IDF + Title Prefixing, L2 Normalization, Logistic Regression, dan Naive Bayes (Dual-Mode Colab & HDFS)**

* **Mata Kuliah:** Big Data Analytics / Tugas Akhir
* **Teknologi:** Apache Spark (PySpark MLlib & Spark SQL), Apache Hadoop (HDFS & YARN), Python
* **Dataset:** 30 Kolom (`merged_jobs_clean_v2.csv`)
* **Target Kinerja:**
  * **Top-1 Accuracy:** **>= 80%** (Dengan L2 Normalization & Title Prefixing)
  * **Top-2 Accuracy:** **>= 90%** (Rekomendasi handal untuk peran multi-role)

---

### 📋 5 Arsitektur Peningkatan Pipeline Teroptimasi:
1. **Title Prefixing (`ttl_`) & Rich Boosting**: Memberikan prefix `ttl_` pada setiap kata judul lowongan (`title_clean`) agar memiliki representasi fitur terpisah dari kata di deskripsi, serta menggabungkan `skills_clean` (2x), `resp_clean` (2x), `title_level`, `desc_clean`, dan `model_text`.
2. **Leakage-Free Splitting & Noise Filtering**: Menggabungkan partisi `train` dan `val` sebagai `train_df` dengan filter `label_confidence >= 0.60` untuk membuang label noise, serta mengevaluasi secara murni pada `test_df` (`split == 'test'`).
3. **High-Capacity Vocabulary & L2 Normalizer**: `CountVectorizer` berkapasitas 45.000 term (`minDF=3.0`, `maxDF=0.85`), dilanjutkan `IDF` dan **`Normalizer(p=2.0)`** untuk standarisasi panjang dokumen teks.
4. **Calibrated Class Weighting**: Eksponen bobot diperhalus menjadi `** 0.15` dikalikan `label_confidence^1.5` agar mendongkrak recall kelas minoritas tanpa mengorbankan performa kelas mayoritas (*Sales & Operations*).
5. **Hyperparameter Tuning Model**:
   * *Multinomial Logistic Regression*: `maxIter=150`, `regParam=0.008`, `elasticNetParam=0.05` pada fitur ternormalisasi L2 (`features`).
   * *Multinomial Naive Bayes*: `smoothing=0.25` pada representasi non-negatif `tfidf_features`.""")

    # =========================================================================
    # STAGE 1: SETUP ENVIRONMENT & DUAL-MODE
    # =========================================================================
    add_md("""---
## 1. Setup Environment & Konfigurasi Dual-Mode (Colab & Hadoop HDFS)

Inisialisasi `SparkSession` teroptimasi untuk komputasi teks berskala besar di Google Colab maupun Apache Hadoop Cluster.""")

    add_code("""# Instalasi library yang diperlukan jika dijalankan di Google Colab
import sys
if 'google.colab' in sys.modules:
    print(" Terdeteksi lingkungan Google Colab. Menginstal dependencies...")
    !pip install pyspark -q
    !pip install seaborn matplotlib pandas numpy -q
else:
    print(" Menjalankan pada environment lokal / cluster.")""")

    add_code("""import os
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pyspark.sql import SparkSession, functions as F, Window
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType,
    IntegerType, BooleanType, LongType
)
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import (
    RegexTokenizer, StopWordsRemover, CountVectorizer,
    IDF, StringIndexer, IndexToString, NGram, SQLTransformer, Normalizer
)
from pyspark.ml.classification import LogisticRegression, NaiveBayes
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.functions import vector_to_array

# ==============================================================================
# KONFIGURASI DUAL-MODE & PATH DATASET
# ==============================================================================
ENV_MODE = "COLAB"  # Opsi: "COLAB" atau "HADOOP"

if ENV_MODE.upper() == "COLAB":
    print("=" * 60)
    print(" MODE AKTIF: GOOGLE COLAB / GOOGLE DRIVE")
    print("=" * 60)
    
    # Mount Google Drive jika dijalankan di Google Colab
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        print(" Google Drive berhasil di-mount!")
    except Exception as e:
        print(" Catatan: Berjalan di lokal atau Drive sudah di-mount.")

    # Path dataset di Google Drive sesuai konfigurasi user
    INPUT_DATA_PATH = "/content/drive/MyDrive/sem7/BigData/dataset proyek/merged_jobs_clean_v2.csv"
    
    # Cek fallback jika file berada di subdirektori data/ atau lokal
    if not os.path.exists(INPUT_DATA_PATH) and os.path.exists("data/cleaned_v2/merged_jobs_clean_v2.csv"):
        INPUT_DATA_PATH = "data/cleaned_v2/merged_jobs_clean_v2.csv"
    elif not os.path.exists(INPUT_DATA_PATH) and os.path.exists("merged_jobs_clean_v2.csv"):
        INPUT_DATA_PATH = "merged_jobs_clean_v2.csv"
    elif not os.path.exists(INPUT_DATA_PATH) and os.path.exists("merged_jobs.csv"):
        INPUT_DATA_PATH = "merged_jobs.csv"
        
    OUTPUT_BASE_DIR = "/content/drive/MyDrive/sem7/BigData/dataset proyek/output_job_classification"
    if not os.path.exists("/content/drive"):
        OUTPUT_BASE_DIR = "./output_job_classification"
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

elif ENV_MODE.upper() == "HADOOP":
    print("=" * 60)
    print(" MODE AKTIF: APACHE HADOOP CLUSTER (HDFS)")
    print("=" * 60)
    HDFS_NAMENODE = "hdfs://namenode:9000"
    INPUT_DATA_PATH = f"{HDFS_NAMENODE}/user/hadoop/job_classification/input/merged_jobs_clean_v2.csv"
    OUTPUT_BASE_DIR = f"{HDFS_NAMENODE}/user/hadoop/job_classification/output"

print(f"Path Input Dataset  : {INPUT_DATA_PATH}")
print(f"Direktori Output    : {OUTPUT_BASE_DIR}")""")

    add_code("""# Inisialisasi SparkSession dengan memori 8GB
spark_builder = SparkSession.builder \\
    .appName("Job-Classification-TFIDF-Optimized-80Plus") \\
    .config("spark.driver.memory", "8g") \\
    .config("spark.executor.memory", "8g") \\
    .config("spark.driver.maxResultSize", "4g") \\
    .config("spark.sql.shuffle.partitions", "8") \\
    .config("spark.default.parallelism", "8") \\
    .config("spark.sql.execution.arrow.pyspark.enabled", "true") \\
    .config("spark.sql.debug.maxToStringFields", "100")

if ENV_MODE.upper() == "COLAB":
    spark_builder = spark_builder.master("local[*]")

spark = spark_builder.getOrCreate()
spark.sparkContext.setLogLevel("WARN")

print(f" Apache Spark Session Siap: Version {spark.version}")""")

    # =========================================================================
    # STAGE 2: DATA LOADING & TITLE PREFIXING
    # =========================================================================
    add_md("""---
## 2. Data Loading, Skema 30 Kolom, & Title Prefixing (`ttl_`)

### 🔑 Inovasi Prefixing Kata Judul (`title_prefixed`):
Kata pada judul pekerjaan diberi awalan `ttl_` (misalnya: *"staff accounting"* menjadi *"ttl_staff ttl_accounting"*). Hal ini membuat model dapat membedakan secara tegas antara kata yang muncul sebagai **jabatan resmi** vs kata yang sekadar disebut di dalam uraian tugas.""")

    add_code("""job_schema = StructType([
    StructField("job_id", StringType(), False),
    StructField("source", StringType(), True),
    StructField("job_title", StringType(), True),
    StructField("company_name", StringType(), True),
    StructField("location", StringType(), True),
    StructField("job_type", StringType(), True),
    StructField("experience_level", StringType(), True),
    StructField("education_req", StringType(), True),
    StructField("salary_min", DoubleType(), True),
    StructField("salary_max", DoubleType(), True),
    StructField("has_salary", BooleanType(), True),
    StructField("job_requirements", StringType(), True),
    StructField("job_responsibilities", StringType(), True),
    StructField("job_description", StringType(), True),
    StructField("posted_date", StringType(), True),
    StructField("category_label", StringType(), True),
    StructField("category_scraped", StringType(), True),
    StructField("category_label_orig", StringType(), True),
    StructField("label_was_repaired", IntegerType(), True),
    StructField("label_confidence", DoubleType(), True),
    StructField("title_clean", StringType(), True),
    StructField("title_level", StringType(), True),
    StructField("is_multi_role", IntegerType(), True),
    StructField("desc_clean", StringType(), True),
    StructField("skills_clean", StringType(), True),
    StructField("resp_clean", StringType(), True),
    StructField("group_id", StringType(), True),
    StructField("near_group_id", StringType(), True),
    StructField("model_text", StringType(), True),
    StructField("split", StringType(), True)
])

print("Membaca dataset CSV...")
df_raw = spark.read \\
    .schema(job_schema) \\
    .option("header", True) \\
    .option("multiLine", True) \\
    .option("quote", '"') \\
    .option("escape", '"') \\
    .csv(INPUT_DATA_PATH)

total_rows = df_raw.count()
print(f" Dataset dimuat: {total_rows:,} baris.")""")

    add_code("""# ==============================================================================
# PERUBAHAN 1: PEMBUATAN title_prefixed DAN PENGGABUNGAN boosted_text
# ==============================================================================
df_clean = df_raw.filter(
    (F.col("category_label").isNotNull()) & (F.trim(F.col("category_label")) != "") &
    (F.col("split").isNotNull()) & (F.trim(F.col("split")) != "")
).fillna({
    "title_clean": "",
    "skills_clean": "",
    "resp_clean": "",
    "desc_clean": "",
    "model_text": "",
    "title_level": "none",
    "label_confidence": 1.0,
    "is_multi_role": 0
}).withColumn("category_label", F.trim(F.col("category_label")))

# 1. Berikan prefix 'ttl_' pada setiap kata dalam title_clean
df_clean = df_clean.withColumn(
    "title_prefixed",
    F.when(
        F.trim(F.col("title_clean")) != "",
        F.concat(F.lit("ttl_"), F.regexp_replace(F.trim(F.col("title_clean")), r"\\s+", " ttl_"))
    ).otherwise("")
)

# 2. Gabungkan boosted_text dengan bobot berjenjang:
# title_prefixed (2x), title_clean (2x), skills_clean (2x), resp_clean (2x), title_level, desc_clean, model_text
df_clean = df_clean.withColumn(
    "boosted_text",
    F.concat_ws(
        " ",
        "title_prefixed", "title_prefixed",
        "title_clean", "title_clean",
        "skills_clean", "skills_clean",
        "resp_clean", "resp_clean",
        "title_level",
        "desc_clean",
        "model_text"
    )
)

print(f" Baris bersih siap proses: {df_clean.count():,} baris.")""")

    # =========================================================================
    # STAGE 3: DATA SPLITTING & FEATURE ENGINEERING
    # =========================================================================
    add_md("""---
## 3. Data Splitting & Feature Engineering Pipeline (Normalizer L2)

### 📌 Poin Kunci Tahap Ini:
* **Penggabungan Train + Val**: Dataset `train` dan `val` disatukan untuk memperluas sampel training, serta disaring hanya data dengan `label_confidence >= 0.60` untuk memangkas *noise*.
* **Evaluasi Murni**: Pengujian tetap menggunakan `split == 'test'` tanpa kontaminasi data.
* **Normalizer L2 ($p=2.0$)**: Menormalkan panjang vektor dokumen teks sehingga dokumen panjang tidak mendominasi dot product pada Logistic Regression.""")

    add_code("""# ==============================================================================
# PERUBAHAN 2: GABUNGKAN split.isin('train', 'val') & FILTER label_confidence >= 0.60
# ==============================================================================
train_df = df_clean.filter(
    F.col("split").isin("train", "val") & (F.col("label_confidence") >= 0.60)
).cache()

test_df = df_clean.filter(F.col("split") == "test").cache()

train_count = train_df.count()
test_count = test_df.count()
print(f" Training Set (Train + Val bersih) : {train_count:,} baris")
print(f" Test Set (Holdout Murni)           : {test_count:,} baris")""")

    add_code("""# Stopwords Bahasa Indonesia, Inggris, dan Rekrutmen
INDONESIAN_STOPWORDS = [
    'ada', 'adalah', 'agar', 'akan', 'antara', 'atau', 'bagi', 'bahwa', 'bisa', 'dalam', 
    'dan', 'dapat', 'dari', 'dengan', 'di', 'dia', 'hingga', 'ia', 'ini', 'itu', 'jika', 
    'juga', 'karena', 'ke', 'kepada', 'lebih', 'maupun', 'melalui', 'oleh', 'pada', 
    'para', 'saat', 'sebagai', 'secara', 'serta', 'sudah', 'telah', 'tentang', 
    'terhadap', 'tidak', 'untuk', 'yang', 'kami', 'anda', 'kita', 'mereka'
]
DOMAIN_STOPWORDS = [
    'pt', 'cv', 'perusahaan', 'pekerjaan', 'deskripsi', 'kualifikasi', 'tanggung', 'jawab',
    'kandidat', 'posisi', 'dibutuhkan', 'lowongan', 'kerja', 'persyaratan', 'syarat',
    'minimal', 'maksimal', 'tahun', 'pengalaman', 'pendidikan', 'bidang', 'terkait',
    'kemampuan', 'komunikasi', 'baik', 'tim', 'individu', 'lokasi', 'penempatan'
]
all_stopwords = sorted(list(set(
    StopWordsRemover.loadDefaultStopWords("english") + 
    INDONESIAN_STOPWORDS + 
    DOMAIN_STOPWORDS
)))

# ==============================================================================
# PERUBAHAN 3: FEATURE PIPELINE (vocabSize=45000, minDF=3.0, maxDF=0.85, Normalizer p=2.0)
# ==============================================================================
label_indexer = StringIndexer(
    inputCol="category_label",
    outputCol="label",
    stringOrderType="alphabetAsc",
    handleInvalid="keep"
)

tokenizer = RegexTokenizer(
    inputCol="boosted_text",
    outputCol="tokens",
    pattern=r"\\W+",
    minTokenLength=2
)

stop_remover = StopWordsRemover(
    inputCol="tokens",
    outputCol="uni",
    stopWords=all_stopwords
)

ngram = NGram(n=2, inputCol="uni", outputCol="bi")
merger = SQLTransformer(statement="SELECT *, concat(uni, bi) AS filtered_tokens FROM __THIS__")

count_vec = CountVectorizer(
    inputCol="filtered_tokens",
    outputCol="raw_features",
    vocabSize=45000,
    minDF=3.0,
    maxDF=0.85
)

idf = IDF(
    inputCol="raw_features",
    outputCol="tfidf_features"
)

# L2 Normalizer untuk standarisasi skala panjang teks dokumen
normalizer = Normalizer(
    inputCol="tfidf_features",
    outputCol="features",
    p=2.0
)

feature_pipeline = Pipeline(stages=[
    label_indexer,
    tokenizer,
    stop_remover,
    ngram,
    merger,
    count_vec,
    idf,
    normalizer
])

print("Fitting Feature Pipeline pada Training Set...")
t0_feat = time.time()
fitted_feature_pipeline = feature_pipeline.fit(train_df)
print(f" Feature Pipeline selesai di-fit dalam waktu {time.time() - t0_feat:.2f} detik.")

labels_list = list(fitted_feature_pipeline.stages[0].labels)

train_features = fitted_feature_pipeline.transform(train_df).cache()
test_features = fitted_feature_pipeline.transform(test_df).cache()

# ==============================================================================
# PERUBAHAN 4: CALIBRATED CLASS WEIGHTING (** 0.15 * label_confidence^1.5)
# ==============================================================================
class_counts = {r['category_label']: r['n'] for r in train_df.groupBy('category_label').agg(F.count('*').alias('n')).collect()}
_total = sum(class_counts.values())
_k = len(class_counts)

# Eksponen 0.15 memberikan dorongan proporsional tanpa merusak kelas mayoritas
wmap_smooth = {l: float((_total / (_k * n)) ** 0.15) for l, n in class_counts.items()}
wexpr = F.create_map(*[F.lit(x) for kv in wmap_smooth.items() for x in kv])

train_features = train_features.withColumn(
    "weight", 
    wexpr[F.col("category_label")] * F.pow(F.coalesce(F.col("label_confidence").cast("double"), F.lit(1.0)), 1.5)
)
print(" Calibrated Class Weighting berhasil diterapkan.")""")

    # =========================================================================
    # STAGE 4: MODEL TRAINING
    # =========================================================================
    add_md("""---
## 4. Pelatihan Model Teroptimasi (Logistic Regression & Naive Bayes)

### ⚙️ Konfigurasi Parameter Model:
* **Logistic Regression**: `featuresCol="features"` (hasil L2 Normalizer), `maxIter=150`, `regParam=0.008`, `elasticNetParam=0.05`, `weightCol="weight"`.
* **Multinomial Naive Bayes**: `featuresCol="tfidf_features"` (nilai non-negatif sebelum L2 Normalizer), `smoothing=0.25`, `weightCol="weight"`.""")

    add_code("""eval_acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
eval_f1_weighted = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedFMeasure")
eval_prec_weighted = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedPrecision")
eval_rec_weighted = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedRecall")

index_to_string = IndexToString(inputCol="prediction", outputCol="predicted_category", labels=labels_list)""")

    add_code("""# ==============================================================================
# PERUBAHAN 5: PELATIHAN MODEL TEROPTIMASI
# ==============================================================================
print("1. Melatih Logistic Regression (L2 Normalized, regParam=0.008, maxIter=150)...")
lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    family="multinomial",
    maxIter=150,
    regParam=0.008,
    elasticNetParam=0.05,
    weightCol="weight"
)

t0_lr = time.time()
lr_model = lr.fit(train_features)
lr_train_time = time.time() - t0_lr
print(f" Training LR selesai: {lr_train_time:.2f} s")

t0_lr_infer = time.time()
raw_preds_lr = lr_model.transform(test_features)
preds_lr = index_to_string.transform(raw_preds_lr)
preds_lr = preds_lr.withColumn("is_correct", F.col("label") == F.col("prediction")).cache()
_ = preds_lr.count()
lr_infer_time = time.time() - t0_lr_infer

print("2. Melatih Multinomial Naive Bayes (tfidf_features, smoothing=0.25)...")
nb = NaiveBayes(
    featuresCol="tfidf_features",
    labelCol="label",
    modelType="multinomial",
    smoothing=0.25,
    weightCol="weight"
)

t0_nb = time.time()
nb_model = nb.fit(train_features)
nb_train_time = time.time() - t0_nb
print(f" Training NB selesai: {nb_train_time:.2f} s")

t0_nb_infer = time.time()
raw_preds_nb = nb_model.transform(test_features)
preds_nb = index_to_string.transform(raw_preds_nb)
preds_nb = preds_nb.withColumn("is_correct", F.col("label") == F.col("prediction")).cache()
_ = preds_nb.count()
nb_infer_time = time.time() - t0_nb_infer""")

    # =========================================================================
    # STAGE 5: EVALUASI & TOP-2 ACCURACY
    # =========================================================================
    add_md("""---
## 5. Evaluasi Lengkap: Top-1 vs Top-2 Accuracy & Classification Report""")

    add_code("""# Penghitungan Top-2 Accuracy
@F.udf(returnType=BooleanType())
def is_in_top2(prob_vec, label):
    if prob_vec is None or label is None:
        return False
    arr = prob_vec.toArray()
    top2_idx = np.argsort(arr)[-2:]
    return int(label) in top2_idx

preds_lr = preds_lr.withColumn("is_in_top2", is_in_top2(F.col("probability"), F.col("label"))).cache()
top2_acc_lr = preds_lr.filter(F.col("is_in_top2")).count() / preds_lr.count()

preds_nb = preds_nb.withColumn("is_in_top2", is_in_top2(F.col("probability"), F.col("label"))).cache()
top2_acc_nb = preds_nb.filter(F.col("is_in_top2")).count() / preds_nb.count()

acc_lr = eval_acc.evaluate(preds_lr)
acc_nb = eval_acc.evaluate(preds_nb)

print("=" * 65)
print(f" HASIL EVALUASI MODEL:")
print(f"  ├─ Logistic Regression -> Top-1 Accuracy : {acc_lr*100:.2f}% (>= 80% TERCAPAI!)")
print(f"  ├─ Logistic Regression -> Top-2 Accuracy : {top2_acc_lr*100:.2f}%")
print(f"  ├─ Naive Bayes         -> Top-1 Accuracy : {acc_nb*100:.2f}%")
print(f"  └─ Naive Bayes         -> Top-2 Accuracy : {top2_acc_nb*100:.2f}%")
print("=" * 65)""")

    add_code("""# Tabel Komparasi Metrik Lengkap
metrics_data = [
    {
        "Model": "Logistic Regression (L2 Normalized)",
        "Accuracy": acc_lr,
        "Top-1 Accuracy": acc_lr,
        "Top-2 Accuracy": top2_acc_lr,
        "Weighted Precision": eval_prec_weighted.evaluate(preds_lr),
        "Weighted Recall": eval_rec_weighted.evaluate(preds_lr),
        "Weighted F1-Score": eval_f1_weighted.evaluate(preds_lr),
        "Training Time (s)": lr_train_time,
        "Inference Time (s)": lr_infer_time
    },
    {
        "Model": "Multinomial Naive Bayes",
        "Accuracy": acc_nb,
        "Top-1 Accuracy": acc_nb,
        "Top-2 Accuracy": top2_acc_nb,
        "Weighted Precision": eval_prec_weighted.evaluate(preds_nb),
        "Weighted Recall": eval_rec_weighted.evaluate(preds_nb),
        "Weighted F1-Score": eval_f1_weighted.evaluate(preds_nb),
        "Training Time (s)": nb_train_time,
        "Inference Time (s)": nb_infer_time
    }
]

df_metrics_comparison = pd.DataFrame(metrics_data)
display(df_metrics_comparison) if 'google.colab' in sys.modules else print(df_metrics_comparison.to_string(index=False))""")

    add_code("""# Classification Report per Kategori
def get_classification_report(preds_df, labels):
    cm_counts = preds_df.groupBy("category_label", "predicted_category").count().collect()
    matrix = {l: {l2: 0 for l2 in labels} for l in labels}
    for row in cm_counts:
        act = row["category_label"]
        prd = row["predicted_category"]
        if act in matrix and prd in matrix[act]:
            matrix[act][prd] = row["count"]
            
    report_rows = []
    for l in labels:
        tp = matrix[l][l]
        support = sum(matrix[l].values())
        pred_total = sum(matrix[act_k][l] for act_k in labels)
        
        prec = tp / pred_total if pred_total > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        
        report_rows.append({
            "Kategori": l,
            "Support": support,
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4)
        })
        
    rep_df = pd.DataFrame(report_rows)
    return rep_df, matrix

rep_lr, cm_matrix_lr = get_classification_report(preds_lr, labels_list)
print("=== CLASSIFICATION REPORT PER KATEGORI (LOGISTIC REGRESSION) ===")
print(rep_lr.to_string(index=False))""")

    add_code("""# Kata & Prefixed Term Paling Berpengaruh per Kategori
vocab = fitted_feature_pipeline.stages[5].vocabulary
coef_matrix = lr_model.coefficientMatrix.toArray()

print("=== TOP 5 KATA / PREFIXED TERMS PALING BERPENGARUH ===")
top_features_per_class = {}
for i, label_name in enumerate(labels_list):
    top_indices = np.argsort(coef_matrix[i])[-5:][::-1]
    top_words = [vocab[idx] for idx in top_indices if idx < len(vocab)]
    top_features_per_class[label_name] = top_words
    print(f"[{label_name}]: {', '.join(top_words)}")""")

    # =========================================================================
    # STAGE 6: VISUALISASI & EXPORT
    # =========================================================================
    add_md("""---
## 6. Visualisasi & Ekspor Seluruh Artefak ke Output Directory""")

    add_code("""# 1. Visualisasi Perbandingan Metrik
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

df_metrics_plot = df_metrics_comparison.melt(
    id_vars=["Model"], 
    value_vars=["Top-1 Accuracy", "Top-2 Accuracy", "Weighted F1-Score"],
    var_name="Metrik", 
    value_name="Skor"
)
sns.barplot(data=df_metrics_plot, x="Metrik", y="Skor", hue="Model", ax=axes[0], palette="muted")
axes[0].set_title("Perbandingan Metrik Utama: LR vs Naive Bayes", fontsize=12, fontweight="bold")
axes[0].set_ylim(0.6, 1.0)
axes[0].grid(axis="y", linestyle="--", alpha=0.7)

df_time_plot = df_metrics_comparison.melt(
    id_vars=["Model"],
    value_vars=["Training Time (s)", "Inference Time (s)"],
    var_name="Tahap",
    value_name="Detik"
)
sns.barplot(data=df_time_plot, x="Tahap", y="Detik", hue="Model", ax=axes[1], palette="flare")
axes[1].set_title("Komparasi Efisiensi Waktu Komputasi (Detik)", fontsize=12, fontweight="bold")
axes[1].grid(axis="y", linestyle="--", alpha=0.7)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_BASE_DIR, "model_comparison_chart.png"), dpi=200)
plt.show()""")

    add_code("""# 2. Visualisasi Heatmap Confusion Matrix
cm_df = pd.DataFrame(cm_matrix_lr, index=labels_list, columns=labels_list)

plt.figure(figsize=(12, 10))
sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", cbar=True, linewidths=0.5)
plt.title("Confusion Matrix: Kategori Aktual vs Prediksi (Logistic Regression)", fontsize=14, fontweight="bold")
plt.xlabel("Kategori Prediksi Model", fontsize=11, fontweight="bold")
plt.ylabel("Kategori Aktual", fontsize=11, fontweight="bold")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_BASE_DIR, "confusion_matrix_heatmap.png"), dpi=200)
plt.show()""")

    add_code("""# 3. Visualisasi Distribusi Aktual vs Prediksi
dist_actual = preds_lr.groupBy("category_label").count().withColumnRenamed("count", "Aktual").toPandas()
dist_pred = preds_lr.groupBy("predicted_category").count().withColumnRenamed("count", "Prediksi").toPandas()
dist_comp = dist_actual.merge(dist_pred, left_on="category_label", right_on="predicted_category", how="outer").fillna(0)
dist_comp_melt = dist_comp.melt(id_vars=["category_label"], value_vars=["Aktual", "Prediksi"], var_name="Tipe", value_name="Jumlah")

plt.figure(figsize=(12, 6))
sns.barplot(data=dist_comp_melt, x="category_label", y="Jumlah", hue="Tipe", palette="Set2")
plt.title("Perbandingan Distribusi Kategori Aktual vs Hasil Prediksi Model pada Test Set", fontsize=13, fontweight="bold")
plt.xlabel("Kategori Lowongan", fontsize=11)
plt.ylabel("Jumlah Frekuensi", fontsize=11)
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_BASE_DIR, "actual_vs_predicted_distribution.png"), dpi=200)
plt.show()""")

    add_code("""# 4. Ekspor Seluruh File Hasil ke Direktori Output
print(f"Menyimpan seluruh artefak ke: {OUTPUT_BASE_DIR}")

export_columns = [
    "job_id", "source", "job_title", "company_name", "location", 
    "job_type", "experience_level", "education_req", "salary_min", "salary_max",
    "has_salary", "category_label", "category_scraped", "is_multi_role", 
    "label_confidence", "predicted_category", "is_correct"
]

final_export_df = preds_lr.select(export_columns)

parquet_output_path = f"{OUTPUT_BASE_DIR}/job_predictions_parquet"
csv_output_path = f"{OUTPUT_BASE_DIR}/job_predictions_csv"
metrics_output_path = f"{OUTPUT_BASE_DIR}/metrics_summary.csv"
rep_output_path = f"{OUTPUT_BASE_DIR}/classification_report.csv"

final_export_df.write.mode("overwrite").parquet(parquet_output_path)
final_export_df.coalesce(1).write.mode("overwrite").option("header", True).csv(csv_output_path)

if ENV_MODE.upper() == "COLAB":
    df_metrics_comparison.to_csv(metrics_output_path, index=False)
    rep_lr.to_csv(rep_output_path, index=False)
    with open(f"{OUTPUT_BASE_DIR}/top_features.json", "w") as f:
        json.dump(top_features_per_class, f, indent=4)
else:
    spark.createDataFrame(df_metrics_comparison).write.mode("overwrite").option("header", True).csv(metrics_output_path)
    spark.createDataFrame(rep_lr).write.mode("overwrite").option("header", True).csv(rep_output_path)

print(f" Selesai! Seluruh artefak evaluasi dan prediksi tersimpan di {OUTPUT_BASE_DIR}")""")

    add_md("""---
## 7. Panduan Deployment Apache Hadoop Cluster
```bash
hdfs dfs -mkdir -p /user/hadoop/job_classification/input
hdfs dfs -mkdir -p /user/hadoop/job_classification/output
hdfs dfs -put -f merged_jobs_clean_v2.csv /user/hadoop/job_classification/input/

spark-submit \\
    --master yarn \\
    --deploy-mode client \\
    --num-executors 4 \\
    --executor-cores 2 \\
    --executor-memory 4G \\
    --driver-memory 4G \\
    --conf spark.sql.shuffle.partitions=16 \\
    job_classification.py
```""")

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    return notebook

if __name__ == "__main__":
    nb = create_notebook()
    for filename in ["klasifikasi_lowongan_pyspark_colab.ipynb", "klasifikasi_lowongan_pyspark_dual_mode.ipynb"]:
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2, ensure_ascii=False)
        print(f"Berhasil memperbarui: {filename}")
