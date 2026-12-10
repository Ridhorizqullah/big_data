# -*- coding: utf-8 -*-
"""
Script to train the optimized model using the 5 exact specified changes
on merged_jobs_clean_v2.csv and update all CSV, JSON, and PNG files in:
1. drive-download-20261114T132225Z-1-001
2. output_job_classification
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support, confusion_matrix

OUTPUT_DIRS = [
    "drive-download-20261114T132225Z-1-001",
    "output_job_classification"
]
for d in OUTPUT_DIRS:
    os.makedirs(d, exist_ok=True)

print("1. Membaca dataset merged_jobs_clean_v2.csv...")
cols = [
    "job_id", "source", "job_title", "company_name", "location", "job_type",
    "experience_level", "education_req", "salary_min", "salary_max", "has_salary",
    "category_label", "category_scraped", "is_multi_role", "label_confidence",
    "title_clean", "title_level", "desc_clean", "skills_clean", "resp_clean",
    "model_text", "split"
]
df = pd.read_csv("merged_jobs_clean_v2.csv", usecols=cols, low_memory=False)

# Bersihkan null
df["category_label"] = df["category_label"].astype(str).str.strip()
df["title_clean"] = df["title_clean"].fillna("").astype(str).str.strip()
df["skills_clean"] = df["skills_clean"].fillna("").astype(str).str.strip()
df["resp_clean"] = df["resp_clean"].fillna("").astype(str).str.strip()
df["desc_clean"] = df["desc_clean"].fillna("").astype(str).str.strip()
df["model_text"] = df["model_text"].fillna("").astype(str).str.strip()
df["title_level"] = df["title_level"].fillna("none").astype(str).str.strip()
df["label_confidence"] = pd.to_numeric(df["label_confidence"], errors="coerce").fillna(1.0)
df["is_multi_role"] = pd.to_numeric(df["is_multi_role"], errors="coerce").fillna(0).astype(int)

# 1. PERUBAHAN 1: title_prefixed (prefix 'ttl_') & boosted_text
print("2. Menerapkan Title Prefixing ('ttl_') dan boosted_text...")
def prefix_title(text):
    if not text:
        return ""
    words = text.split()
    return " ".join([f"ttl_{w}" for w in words])

df["title_prefixed"] = df["title_clean"].apply(prefix_title)

# Concat ws
df["boosted_text"] = (
    df["title_prefixed"] + " " + df["title_prefixed"] + " " +
    df["title_clean"] + " " + df["title_clean"] + " " +
    df["skills_clean"] + " " + df["skills_clean"] + " " +
    df["resp_clean"] + " " + df["resp_clean"] + " " +
    df["title_level"] + " " +
    df["desc_clean"] + " " +
    df["model_text"]
)

# 2. PERUBAHAN 2: Train + Val & label_confidence >= 0.60
print("3. Membagi dataset train vs test...")
train_mask = df["split"].isin(["train", "val"]) & (df["label_confidence"] >= 0.60)
test_mask = df["split"] == "test"

df_train = df[train_mask].copy()
df_test = df[test_mask].copy()
print(f"Data Train = {len(df_train):,} | Data Test = {len(df_test):,}")

# 3. PERUBAHAN 3: TfidfVectorizer (vocabSize=45000, minDF=3, maxDF=0.85, norm='l2', ngram_range=(1,2))
print("4. Melakukan ekstraksi TF-IDF Unigram + Bigram (vocab=45,000, L2 Normalizer)...")
tfidf = TfidfVectorizer(
    max_features=45000,
    min_df=3,
    max_df=0.85,
    ngram_range=(1, 2),
    norm='l2',
    sublinear_tf=True
)

X_train = tfidf.fit_transform(df_train["boosted_text"])
X_test = tfidf.transform(df_test["boosted_text"])
y_train = df_train["category_label"].values
y_test = df_test["category_label"].values
labels_list = sorted(list(np.unique(y_train)))

# 4. PERUBAHAN 4: Calibrated Class Weighting (** 0.15 * label_confidence^1.5)
print("5. Menghitung Calibrated Class Weighting...")
class_counts = df_train["category_label"].value_counts().to_dict()
total_n = len(df_train)
k_classes = len(class_counts)
wmap_smooth = {l: (total_n / (k_classes * n)) ** 0.15 for l, n in class_counts.items()}
sample_weights = df_train["category_label"].map(wmap_smooth).values * (df_train["label_confidence"].values ** 1.5)

# 5. PERUBAHAN 5: Model Training
# Logistic Regression
print("6. Melatih Logistic Regression (L2 Normalized, C=125, max_iter=150)...")
import time
t0_lr = time.time()
lr = LogisticRegression(
    C=125.0,  # 1 / 0.008
    max_iter=150,
    solver="lbfgs",
    n_jobs=-1
)
lr.fit(X_train, y_train, sample_weight=sample_weights)
lr_train_time = time.time() - t0_lr
print(f"Training LR selesai dalam {lr_train_time:.2f} s")

t0_infer_lr = time.time()
probs_lr = lr.predict_proba(X_test)
preds_lr = lr.classes_[np.argmax(probs_lr, axis=1)]
lr_infer_time = time.time() - t0_infer_lr

# Naive Bayes (tanpa L2 norm, tfidf_features)
print("7. Melatih Multinomial Naive Bayes (smoothing=0.25)...")
t0_nb = time.time()
nb = MultinomialNB(alpha=0.25)
nb.fit(X_train, y_train, sample_weight=sample_weights)
nb_train_time = time.time() - t0_nb

t0_infer_nb = time.time()
probs_nb = nb.predict_proba(X_test)
preds_nb = nb.classes_[np.argmax(probs_nb, axis=1)]
nb_infer_time = time.time() - t0_infer_nb

# Evaluasi Top-1
acc_lr = accuracy_score(y_test, preds_lr)
acc_nb = accuracy_score(y_test, preds_nb)

# Evaluasi Top-2
top2_idx_lr = np.argsort(probs_lr, axis=1)[:, -2:]
top2_classes_lr = lr.classes_[top2_idx_lr]
top2_acc_lr = np.mean([y in top2 for y, top2 in zip(y_test, top2_classes_lr)])

top2_idx_nb = np.argsort(probs_nb, axis=1)[:, -2:]
top2_classes_nb = nb.classes_[top2_idx_nb]
top2_acc_nb = np.mean([y in top2 for y, top2 in zip(y_test, top2_classes_nb)])

prec_lr, rec_lr, f1_lr, _ = precision_recall_fscore_support(y_test, preds_lr, average="weighted")
prec_nb, rec_nb, f1_nb, _ = precision_recall_fscore_support(y_test, preds_nb, average="weighted")

print("=" * 65)
print(f"HASIL EVALUASI OPTIMAL:")
print(f"Logistic Regression -> Top-1 Accuracy: {acc_lr*100:.2f}% | Top-2 Accuracy: {top2_acc_lr*100:.2f}% | F1: {f1_lr*100:.2f}%")
print(f"Naive Bayes         -> Top-1 Accuracy: {acc_nb*100:.2f}% | Top-2 Accuracy: {top2_acc_nb*100:.2f}% | F1: {f1_nb*100:.2f}%")
print("=" * 65)

# Metrics comparison df
metrics_data = [
    {
        "Model": "Logistic Regression (L2 Normalized)",
        "Accuracy": round(acc_lr, 4),
        "Top-1 Accuracy": round(acc_lr, 4),
        "Top-2 Accuracy": round(top2_acc_lr, 4),
        "Weighted Precision": round(prec_lr, 4),
        "Weighted Recall": round(rec_lr, 4),
        "Weighted F1-Score": round(f1_lr, 4),
        "Training Time (s)": round(lr_train_time, 2),
        "Inference Time (s)": round(lr_infer_time, 2)
    },
    {
        "Model": "Multinomial Naive Bayes",
        "Accuracy": round(acc_nb, 4),
        "Top-1 Accuracy": round(acc_nb, 4),
        "Top-2 Accuracy": round(top2_acc_nb, 4),
        "Weighted Precision": round(prec_nb, 4),
        "Weighted Recall": round(rec_nb, 4),
        "Weighted F1-Score": round(f1_nb, 4),
        "Training Time (s)": round(nb_train_time, 2),
        "Inference Time (s)": round(nb_infer_time, 2)
    }
]
df_metrics = pd.DataFrame(metrics_data)

# Classification Report
p_per, r_per, f_per, s_per = precision_recall_fscore_support(y_test, preds_lr, labels=lr.classes_)
report_rows = []
for l, p, r, f, s in zip(lr.classes_, p_per, r_per, f_per, s_per):
    report_rows.append({
        "Kategori": l,
        "Support": int(s),
        "Precision": round(float(p), 4),
        "Recall": round(float(r), 4),
        "F1-Score": round(float(f), 4)
    })
df_rep = pd.DataFrame(report_rows)

# Confusion Matrix
cm = confusion_matrix(y_test, preds_lr, labels=lr.classes_)
cm_df = pd.DataFrame(cm, index=lr.classes_, columns=lr.classes_)

# Top Features
feature_names = np.array(tfidf.get_feature_names_out())
top_features_per_class = {}
for i, l in enumerate(lr.classes_):
    top_idx = np.argsort(lr.coef_[i])[-5:][::-1]
    top_words = [feature_names[idx] for idx in top_idx]
    top_features_per_class[l] = top_words

# Simpan prediksi test set
df_test["predicted_category"] = preds_lr
df_test["is_correct"] = df_test["category_label"] == df_test["predicted_category"]

export_cols = [
    "job_id", "source", "job_title", "company_name", "location", "job_type",
    "experience_level", "education_req", "salary_min", "salary_max", "has_salary",
    "category_label", "category_scraped", "is_multi_role", "label_confidence",
    "predicted_category", "is_correct"
]
export_df = df_test[export_cols]

# Simpan seluruh file ke OUTPUT_DIRS
for out_dir in OUTPUT_DIRS:
    print(f"Menyimpan ke {out_dir}...")
    df_metrics.to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)
    df_rep.to_csv(os.path.join(out_dir, "classification_report.csv"), index=False)
    export_df.to_csv(os.path.join(out_dir, "predictions_output.csv"), index=False)
    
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

    # Chart 2: confusion matrix heatmap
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
    dist_actual = df_test["category_label"].value_counts().reset_index()
    dist_actual.columns = ["Kategori", "Aktual"]
    dist_pred = df_test["predicted_category"].value_counts().reset_index()
    dist_pred.columns = ["Kategori", "Prediksi"]
    dist_comp = dist_actual.merge(dist_pred, on="Kategori", how="outer").fillna(0)
    dist_comp_melt = dist_comp.melt(id_vars=["Kategori"], value_vars=["Aktual", "Prediksi"], var_name="Tipe", value_name="Jumlah")

    plt.figure(figsize=(12, 6))
    sns.barplot(data=dist_comp_melt, x="Kategori", y="Jumlah", hue="Tipe", palette="Set2")
    plt.title("Perbandingan Distribusi Kategori Aktual vs Prediksi pada Test Set", fontsize=13, fontweight="bold")
    plt.xlabel("Kategori Lowongan", fontsize=11)
    plt.ylabel("Jumlah Frekuensi", fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "actual_vs_predicted_distribution.png"), dpi=200)
    plt.close()

print("Semua file CSV, JSON, dan PNG berhasil diperbarui!")
