# -*- coding: utf-8 -*-
"""
Shared text preprocessing utilities for both PySpark training/export and FastAPI inference.
Ensures 100% identical feature preparation (ttl_ prefixing, boosted_text, stopwords).
"""
import re
from pyspark.sql import DataFrame, functions as F

INDONESIAN_STOPWORDS = [
    "ada", "adalah", "agar", "akan", "antara", "atau", "bagi", "bahwa", "bisa", "dalam",
    "dan", "dapat", "dari", "dengan", "di", "dia", "hingga", "ia", "ini", "itu", "jika",
    "juga", "karena", "ke", "kepada", "lebih", "maupun", "melalui", "oleh", "pada",
    "para", "saat", "sebagai", "secara", "serta", "sudah", "telah", "tentang",
    "terhadap", "tidak", "untuk", "yang", "kami", "anda", "kita", "mereka"
]

DOMAIN_STOPWORDS = [
    "pt", "cv", "perusahaan", "pekerjaan", "deskripsi", "kualifikasi", "tanggung", "jawab",
    "kandidat", "posisi", "dibutuhkan", "lowongan", "kerja", "persyaratan", "syarat",
    "minimal", "maksimal", "tahun", "pengalaman", "pendidikan", "bidang", "terkait",
    "kemampuan", "komunikasi", "baik", "tim", "individu", "lokasi", "penempatan"
]


def clean_text_py(text: str) -> str:
    """Normalize raw text (lowercase, strip punctuation/extra spaces) for inference inputs."""
    if not text:
        return ""
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", str(text).lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def add_boosted_text_columns(df: DataFrame) -> DataFrame:
    """
    Apply identical title_prefixed ('ttl_') and boosted_text concatenation
    used in the PySpark training pipeline.
    """
    df_filled = df.fillna({
        "title_clean": "",
        "skills_clean": "",
        "resp_clean": "",
        "desc_clean": "",
        "model_text": "",
        "title_level": "none",
    })

    df_prefixed = df_filled.withColumn(
        "title_prefixed",
        F.when(
            F.trim(F.col("title_clean")) != "",
            F.concat(F.lit("ttl_"), F.regexp_replace(F.trim(F.col("title_clean")), r"\s+", " ttl_")),
        ).otherwise(""),
    )

    return df_prefixed.withColumn(
        "boosted_text",
        F.concat_ws(
            " ",
            "title_prefixed", "title_prefixed",
            "title_clean", "title_clean",
            "skills_clean", "skills_clean",
            "resp_clean", "resp_clean",
            "title_level",
            "desc_clean",
            "model_text",
        ),
    )
