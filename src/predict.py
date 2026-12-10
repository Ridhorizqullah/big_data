"""Batch inference using the validation-selected, fully refitted PipelineModel."""
import argparse
import json
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import PipelineModel
from common import read_csv, canonical, named_predictions, reserve, write_json, filesystem


def read_json(spark, path):
    fs, p = filesystem(spark, path)
    stream = fs.open(p)
    reader = spark._jvm.java.io.BufferedReader(spark._jvm.java.io.InputStreamReader(stream, 'UTF-8'))
    lines = []
    try:
        line = reader.readLine()
        while line is not None:
            lines.append(line)
            line = reader.readLine()
    finally:
        reader.close()
    return json.loads('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifacts', required=True)
    parser.add_argument('--input', required=True, help='Canonical 17-column CSV, same header/order as training')
    parser.add_argument('--output', required=True, help='New versioned HDFS URI')
    args = parser.parse_args()
    if not args.output.startswith('hdfs://'):
        parser.error('--output must be an HDFS URI')
    spark = SparkSession.builder.appName('jobs-predict').getOrCreate()
    spark.sparkContext.setLogLevel('WARN')
    try:
        reserve(spark, args.output)
        root = args.artifacts.rstrip('/')
        read_json(spark, root + '/SUCCESS.json')
        selection = read_json(spark, root + '/selection.json')
        labels = read_json(spark, root + '/labels.json')
        model = PipelineModel.load(root + '/models/' + selection['winner'])
        data = canonical(read_csv(spark, args.input)).withColumn('job_id', F.col('row_fingerprint')).cache()
        # Keep every input row: unlike supervised training inference does not deduplicate.
        count = data.count()
        result = named_predictions(model.transform(data), labels, selection['winner']).cache()
        if result.count() != count:
            raise AssertionError('Prediction row count changed')
        result.select('job_id', 'original_job_id', 'source', 'job_title', 'location', 'posted_date', 'predicted_category', 'confidence', 'prob_json', 'run_id', 'predicted_at').write.parquet(args.output + '/predictions')
        result.groupBy('predicted_category').count().write.parquet(args.output + '/distribution')
        result.groupBy('location', 'predicted_category').count().write.parquet(args.output + '/location_distribution')
        result.withColumn('posted_month', F.substring('posted_date', 1, 7)).groupBy('posted_month', 'predicted_category').count().write.parquet(args.output + '/month_distribution')
        write_json(spark, args.output + '/SUCCESS.json', {'rows': count, 'run_id': selection['winner'], 'warning': 'Prediction distribution is not accuracy; confidence is not calibrated'})
    finally:
        spark.stop()


if __name__ == '__main__':
    main()
