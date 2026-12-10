# -*- coding: utf-8 -*-
"""
Export trained PySpark MLlib PipelineModel, LogisticRegressionModel, NaiveBayesModel,
and labels metadata to disk (saved_models/v2/) for production inference without retraining.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType, IntegerType, BooleanType
)
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    RegexTokenizer, StopWordsRemover, CountVectorizer,
    IDF, StringIndexer, NGram, SQLTransformer, Normalizer
)
from pyspark.ml.classification import LogisticRegression, NaiveBayes

from inference_service.preprocessing import (
    INDONESIAN_STOPWORDS,
    DOMAIN_STOPWORDS,
    add_boosted_text_columns,
)


def get_schema() -> StructType:
    return StructType([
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
        StructField("split", StringType(), True),
    ])


def main():
    parser = argparse.ArgumentParser(description="Train and export PySpark models for serving.")
    parser.add_argument("--data", default="merged_jobs_clean_v2.csv", help="Path to 30-column dataset CSV")
    parser.add_argument("--out", default="saved_models/v2", help="Output directory for saved PySpark models")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    spark = (
        SparkSession.builder
        .appName("Export-PySpark-Job-Classification-Models")
        .config("spark.driver.memory", "8g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        df_raw = (
            spark.read.schema(get_schema())
            .option("header", True)
            .option("multiLine", True)
            .option("quote", '"')
            .option("escape", '"')
            .csv(args.data)
        )

        df_clean = (
            df_raw.filter(
                (F.col("category_label").isNotNull()) & (F.trim(F.col("category_label")) != "") &
                (F.col("split").isNotNull()) & (F.trim(F.col("split")) != "")
            )
            .fillna({"label_confidence": 1.0, "is_multi_role": 0})
            .withColumn("category_label", F.trim(F.col("category_label")))
        )
        df_clean = add_boosted_text_columns(df_clean)

        train_df = df_clean.filter(
            F.col("split").isin("train", "val") & (F.col("label_confidence") >= 0.60)
        ).cache()

        all_stopwords = sorted(list(set(
            StopWordsRemover.loadDefaultStopWords("english")
            + INDONESIAN_STOPWORDS
            + DOMAIN_STOPWORDS
        )))

        feature_pipeline = Pipeline(stages=[
            StringIndexer(inputCol="category_label", outputCol="label", stringOrderType="alphabetAsc", handleInvalid="keep"),
            RegexTokenizer(inputCol="boosted_text", outputCol="tokens", pattern=r"\W+", minTokenLength=2),
            StopWordsRemover(inputCol="tokens", outputCol="uni", stopWords=all_stopwords),
            NGram(n=2, inputCol="uni", outputCol="bi"),
            SQLTransformer(statement="SELECT *, concat(uni, bi) AS filtered_tokens FROM __THIS__"),
            CountVectorizer(inputCol="filtered_tokens", outputCol="raw_features", vocabSize=45000, minDF=3.0, maxDF=0.85),
            IDF(inputCol="raw_features", outputCol="tfidf_features"),
            Normalizer(inputCol="tfidf_features", outputCol="features", p=2.0),
        ])

        t0 = time.time()
        fitted_pipeline = feature_pipeline.fit(train_df)
        labels_list = list(fitted_pipeline.stages[0].labels)
        train_features = fitted_pipeline.transform(train_df).cache()

        class_counts = {
            r["category_label"]: r["n"]
            for r in train_df.groupBy("category_label").agg(F.count("*").alias("n")).collect()
        }
        total = sum(class_counts.values())
        k = len(class_counts)
        wmap = {l: float((total / (k * n)) ** 0.15) for l, n in class_counts.items()}
        wexpr = F.create_map(*[F.lit(x) for kv in wmap.items() for x in kv])

        train_features = train_features.withColumn(
            "weight",
            wexpr[F.col("category_label")] * F.pow(F.coalesce(F.col("label_confidence").cast("double"), F.lit(1.0)), 1.5),
        )

        lr_model = LogisticRegression(
            featuresCol="features",
            labelCol="label",
            family="multinomial",
            maxIter=150,
            regParam=0.008,
            elasticNetParam=0.05,
            weightCol="weight",
        ).fit(train_features)

        nb_model = NaiveBayes(
            featuresCol="tfidf_features",
            labelCol="label",
            modelType="multinomial",
            smoothing=0.25,
            weightCol="weight",
        ).fit(train_features)

        fitted_pipeline.write().overwrite().save(os.path.join(args.out, "feature_pipeline"))
        lr_model.write().overwrite().save(os.path.join(args.out, "lr_model"))
        nb_model.write().overwrite().save(os.path.join(args.out, "nb_model"))

        with open(os.path.join(args.out, "labels.json"), "w", encoding="utf-8") as f:
            json.dump({"labels": labels_list, "version_tag": "v2.0-pyspark-l2"}, f, indent=2)

        print(f"Exported PySpark pipeline & models to {args.out} in {time.time() - t0:.2f}s")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
