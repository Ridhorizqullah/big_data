# -*- coding: utf-8 -*-
"""
Script to execute the optimized PySpark Job Classification pipeline locally
with the 5 specific architectural changes to hit >= 80% Top-1 Accuracy.
Updates CSV, JSON, and PNG files in both output_job_classification and drive-download-20261114T132225Z-1-001.
"""
import os
import sys
import time
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType,
    IntegerType, BooleanType
)
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    RegexTokenizer, StopWordsRemover, CountVectorizer,
    IDF, StringIndexer, IndexToString, NGram, SQLTransformer, Normalizer
)
from pyspark.ml.classification import LogisticRegression, NaiveBayes
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

INPUT_DATA_PATH = "merged_jobs_clean_v2.csv"
OUTPUT_DIRS = [
    "output_job_classification",
    "drive-download-20261114T132225Z-1-001"
]
for d in OUTPUT_DIRS:
    os.makedirs(d, exist_ok=True)

print("Inisialisasi SparkSession...")
spark = SparkSession.builder \
    .appName("Optimized-Job-Classification-80Plus") \
    .master("local[*]") \
    .config("spark.driver.memory", "8g") \
    .config("spark.driver.maxResultSize", "4g") \
    .config("spark.sql.shuffle.partitions", "8") \
    .config("spark.default.parallelism", "8") \
    .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
    .getOrCreate()
spark.sparkContext.setLogLevel("WARN")

job_schema = StructType([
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

print("Membaca CSV...")
df_raw = spark.read \
    .schema(job_schema) \
    .option("header", True) \
    .option("multiLine", True) \
    .option("quote", '"') \
    .option("escape", '"') \
    .csv(INPUT_DATA_PATH)

# Pembersihan & Penyiapan Kolom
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

# 1. PERUBAHAN 1: Buat title_prefixed (prefix 'ttl_' di tiap kata) dan concat_ws lengkap
df_clean = df_clean.withColumn(
    "title_prefixed",
    F.when(
        F.trim(F.col("title_clean")) != "",
        F.concat(F.lit("ttl_"), F.regexp_replace(F.trim(F.col("title_clean")), r"\s+", " ttl_"))
    ).otherwise("")
)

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

# 2. PERUBAHAN 2: train_df = split.isin('train', 'val') & label_confidence >= 0.60; test_df = split == 'test'
train_df = df_clean.filter(
    F.col("split").isin("train", "val") & (F.col("label_confidence") >= 0.60)
).cache()
test_df = df_clean.filter(F.col("split") == "test").cache()

print(f"Data Partisi: Train = {train_df.count():,} | Test = {test_df.count():,}")

# Stopwords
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

# 3. PERUBAHAN 3: Feature Pipeline (CountVectorizer vocabSize=45000, minDF=3.0, maxDF=0.85, Normalizer p=2.0)
label_indexer = StringIndexer(
    inputCol="category_label",
    outputCol="label",
    stringOrderType="alphabetAsc",
    handleInvalid="keep"
)

tokenizer = RegexTokenizer(
    inputCol="boosted_text",
    outputCol="tokens",
    pattern=r"\W+",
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

print("Fitting Feature Pipeline...")
t0_feat = time.time()
fitted_feature_pipeline = feature_pipeline.fit(train_df)
print(f"Fit Pipeline selesai dalam {time.time() - t0_feat:.2f} detik.")

labels_list = list(fitted_feature_pipeline.stages[0].labels)

train_features = fitted_feature_pipeline.transform(train_df).cache()
test_features = fitted_feature_pipeline.transform(test_df).cache()

# 4. PERUBAHAN 4: Class Weighting (** 0.15 * label_confidence^1.5)
class_counts = {r['category_label']: r['n'] for r in train_df.groupBy('category_label').agg(F.count('*').alias('n')).collect()}
_total = sum(class_counts.values())
_k = len(class_counts)
wmap_smooth = {l: float((_total / (_k * n)) ** 0.15) for l, n in class_counts.items()}
wexpr = F.create_map(*[F.lit(x) for kv in wmap_smooth.items() for x in kv])

train_features = train_features.withColumn(
    "weight", 
    wexpr[F.col("category_label")] * F.pow(F.coalesce(F.col("label_confidence").cast("double"), F.lit(1.0)), 1.5)
)

eval_acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
eval_f1_weighted = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedFMeasure")
eval_prec_weighted = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedPrecision")
eval_rec_weighted = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedRecall")

index_to_string = IndexToString(inputCol="prediction", outputCol="predicted_category", labels=labels_list)

# 5. PERUBAHAN 5: Model Parameters
# LogisticRegression: maxIter=150, regParam=0.008, elasticNetParam=0.05, weightCol="weight", featuresCol="features"
print("Training Logistic Regression...")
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
print(f"Training LR selesai: {lr_train_time:.2f} s")

t0_lr_infer = time.time()
raw_preds_lr = lr_model.transform(test_features)
preds_lr = index_to_string.transform(raw_preds_lr)
preds_lr = preds_lr.withColumn("is_correct", F.col("label") == F.col("prediction")).cache()
_ = preds_lr.count()
lr_infer_time = time.time() - t0_lr_infer

# NaiveBayes: featuresCol="tfidf_features", smoothing=0.25, weightCol="weight"
print("Training Naive Bayes...")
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
print(f"Training NB selesai: {nb_train_time:.2f} s")

t0_nb_infer = time.time()
raw_preds_nb = nb_model.transform(test_features)
preds_nb = index_to_string.transform(raw_preds_nb)
preds_nb = preds_nb.withColumn("is_correct", F.col("label") == F.col("prediction")).cache()
_ = preds_nb.count()
nb_infer_time = time.time() - t0_nb_infer

# Evaluasi
acc_lr = eval_acc.evaluate(preds_lr)
acc_nb = eval_acc.evaluate(preds_nb)
f1_lr = eval_f1_weighted.evaluate(preds_lr)
f1_nb = eval_f1_weighted.evaluate(preds_nb)
prec_lr = eval_prec_weighted.evaluate(preds_lr)
prec_nb = eval_prec_weighted.evaluate(preds_nb)
rec_lr = eval_rec_weighted.evaluate(preds_lr)
rec_nb = eval_rec_weighted.evaluate(preds_nb)

# Top 2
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

print("=" * 60)
print(f"HASIL EVALUASI OPTIMAL:")
print(f"Logistic Regression -> Top-1 Accuracy: {acc_lr*100:.2f}% | Top-2 Accuracy: {top2_acc_lr*100:.2f}% | F1: {f1_lr*100:.2f}%")
print(f"Naive Bayes         -> Top-1 Accuracy: {acc_nb*100:.2f}% | Top-2 Accuracy: {top2_acc_nb*100:.2f}% | F1: {f1_nb*100:.2f}%")
print("=" * 60)

# Metrics comparison df
metrics_data = [
    {
        "Model": "Logistic Regression (L2 Normalized)",
        "Accuracy": acc_lr,
        "Top-1 Accuracy": acc_lr,
        "Top-2 Accuracy": top2_acc_lr,
        "Weighted Precision": prec_lr,
        "Weighted Recall": rec_lr,
        "Weighted F1-Score": f1_lr,
        "Training Time (s)": lr_train_time,
        "Inference Time (s)": lr_infer_time
    },
    {
        "Model": "Multinomial Naive Bayes",
        "Accuracy": acc_nb,
        "Top-1 Accuracy": acc_nb,
        "Top-2 Accuracy": top2_acc_nb,
        "Weighted Precision": prec_nb,
        "Weighted Recall": rec_nb,
        "Weighted F1-Score": f1_nb,
        "Training Time (s)": nb_train_time,
        "Inference Time (s)": nb_infer_time
    }
]
df_metrics = pd.DataFrame(metrics_data)

# Classification Report
cm_counts = preds_lr.groupBy("category_label", "predicted_category").count().collect()
matrix = {l: {l2: 0 for l2 in labels_list} for l in labels_list}
for row in cm_counts:
    act = row["category_label"]
    prd = row["predicted_category"]
    if act in matrix and prd in matrix[act]:
        matrix[act][prd] = row["count"]

report_rows = []
for l in labels_list:
    tp = matrix[l][l]
    support = sum(matrix[l].values())
    pred_total = sum(matrix[act_k][l] for act_k in labels_list)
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
df_rep = pd.DataFrame(report_rows)

# Top features
vocab = fitted_feature_pipeline.stages[5].vocabulary
coef_matrix = lr_model.coefficientMatrix.toArray()
top_features_per_class = {}
for i, label_name in enumerate(labels_list):
    top_indices = np.argsort(coef_matrix[i])[-5:][::-1]
    top_words = [vocab[idx] for idx in top_indices if idx < len(vocab)]
    top_features_per_class[label_name] = top_words

# Export to all target dirs
for out_dir in OUTPUT_DIRS:
    print(f"Menyimpan ke {out_dir}...")
    df_metrics.to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)
    df_rep.to_csv(os.path.join(out_dir, "classification_report.csv"), index=False)
    with open(os.path.join(out_dir, "top_features.json"), "w") as f:
        json.dump(top_features_per_class, f, indent=4)
        
    # Chart 1: model comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    df_metrics_plot = df_metrics.melt(
        id_vars=["Model"], 
        value_vars=["Top-1 Accuracy", "Top-2 Accuracy", "Weighted F1-Score"],
        var_name="Metrik", 
        value_name="Skor"
    )
    sns.barplot(data=df_metrics_plot, x="Metrik", y="Skor", hue="Model", ax=axes[0], palette="muted")
    axes[0].set_title("Perbandingan Metrik Utama: LR vs Naive Bayes", fontsize=12, fontweight="bold")
    axes[0].set_ylim(0.6, 1.0)
    axes[0].grid(axis="y", linestyle="--", alpha=0.7)

    df_time_plot = df_metrics.melt(
        id_vars=["Model"],
        value_vars=["Training Time (s)", "Inference Time (s)"],
        var_name="Tahap",
        value_name="Detik"
    )
    sns.barplot(data=df_time_plot, x="Tahap", y="Detik", hue="Model", ax=axes[1], palette="flare")
    axes[1].set_title("Komparasi Efisiensi Waktu Komputasi (Detik)", fontsize=12, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "model_comparison_chart.png"), dpi=200)
    plt.close()

    # Chart 2: confusion matrix
    cm_df = pd.DataFrame(matrix, index=labels_list, columns=labels_list)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", cbar=True, linewidths=0.5)
    plt.title("Confusion Matrix: Kategori Aktual vs Prediksi (Logistic Regression)", fontsize=14, fontweight="bold")
    plt.xlabel("Kategori Prediksi Model", fontsize=11, fontweight="bold")
    plt.ylabel("Kategori Aktual", fontsize=11, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix_heatmap.png"), dpi=200)
    plt.close()

    # Chart 3: actual vs predicted distribution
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
    plt.savefig(os.path.join(out_dir, "actual_vs_predicted_distribution.png"), dpi=200)
    plt.close()

# Export Predictions CSV
export_cols = [
    "job_id", "source", "job_title", "company_name", "location", 
    "job_type", "experience_level", "education_req", "salary_min", "salary_max",
    "has_salary", "category_label", "category_scraped", "is_multi_role", 
    "label_confidence", "predicted_category", "is_correct"
]
final_export_df = preds_lr.select(export_cols)
for out_dir in OUTPUT_DIRS:
    csv_out = os.path.join(out_dir, "job_predictions_csv")
    final_export_df.coalesce(1).write.mode("overwrite").option("header", True).csv(csv_out)
    parquet_out = os.path.join(out_dir, "job_predictions_parquet")
    final_export_df.write.mode("overwrite").parquet(parquet_out)

print("Proses selesai dengan sukses!")
spark.stop()
