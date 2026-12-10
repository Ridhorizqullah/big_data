"""Run six leakage-aware PySpark baselines. See README before execution."""
import argparse
import time
from pyspark.sql import SparkSession, functions as F, Window
from pyspark.ml.feature import StringIndexer
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from configuration import load_config
from common import (read_csv, canonical, split, make_pipeline, named_predictions,
                    evaluate, reserve, write_json, export_csv)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config/settings.json')
    parser.add_argument('--output', help='New versioned HDFS root; never overwritten')
    parser.add_argument('--dashboard-local', help='Optional file:/// absolute WSL directory, must not exist')
    args = parser.parse_args()
    c = load_config(args.config)
    if args.output:
        c['output'] = args.output
        from configuration import validate_config
        validate_config(c)
    root = c['output'].rstrip('/')
    spark = SparkSession.builder.appName('jobs-six-baselines').getOrCreate()
    spark.sparkContext.setLogLevel('WARN')
    spark.conf.set('spark.sql.shuffle.partitions', c['shuffle_partitions'])
    try:
        reserve(spark, root)
        write_json(spark, root + '/config.json', c)
        write_json(spark, root + '/provenance.json', {
            'label_provenance': 'UNVERIFIED: metrics measure agreement with provided labels, not validated ground truth',
            'source': 'Missing values become unknown; platform origin is not inferred',
            'spark_version': spark.version,
            'selection': 'maximum inner validation weighted F1, ties run_id alphabetically',
            'macro_policy': 'all training labels, undefined denominators zero',
            'singleton_policy': 'train only at each split'})
        raw = read_csv(spark, c['input']).cache()
        raw_count = raw.count()
        raw.groupBy('source').count().write.parquet(root + '/quality/raw_sources')
        raw.select(*[F.sum(F.when(F.trim(F.coalesce(F.col(x), F.lit(''))) == '', 1).otherwise(0)).alias(x) for x in raw.columns]).write.parquet(root + '/quality/missing_values')
        data = canonical(raw).withColumn('category_label', F.trim('category_label')).cache()
        invalid = F.coalesce(F.length('category_label'), F.lit(0)) == 0
        data.filter(invalid).write.parquet(root + '/quality/rejected_empty_label')
        accepted = data.filter(~invalid)
        votes = accepted.groupBy('group_id', 'category_label').count()
        winners = votes.withColumn('rank', F.row_number().over(Window.partitionBy('group_id').orderBy(F.desc('count'), 'category_label'))).filter('rank = 1').select('group_id', F.col('category_label').alias('winning_label'))
        groups = votes.groupBy('group_id').agg(F.count('*').alias('label_count'), F.sum('count').alias('rows'))
        votes.join(groups.filter('label_count > 1'), 'group_id').join(winners, 'group_id').write.parquet(root + '/quality/label_conflicts')
        groups.filter('rows > 1').write.parquet(root + '/quality/duplicate_groups')
        chosen = accepted.join(winners, 'group_id').withColumn('_rank', F.row_number().over(Window.partitionBy('group_id').orderBy((F.col('category_label') != F.col('winning_label')).cast('int'), 'row_fingerprint')))
        clean = chosen.filter('_rank = 1').drop('_rank', 'category_label').withColumnRenamed('winning_label', 'category_label').withColumn('job_id', F.col('group_id')).cache()
        clean_count = clean.count()
        if clean.select('job_id').distinct().count() != clean_count:
            raise ValueError('Nonunique stable IDs')
        clean.write.parquet(root + '/processed')
        outer = split(clean, c['train_fraction'], c['seed'], 'outer_split')
        train = split(outer.filter("outer_split = 'train'"), c['inner_train_fraction'], c['seed'] + 1, 'inner_split')
        test = outer.filter("outer_split = 'test'").withColumn('inner_split', F.lit('not_applicable'))
        full = train.unionByName(test).cache()
        full.write.parquet(root + '/splits/data')
        full.select('job_id', 'group_id', 'category_label', 'outer_split', 'inner_split').withColumn('seed', F.lit(c['seed'])).write.parquet(root + '/splits/assignments')
        if full.groupBy('group_id').agg(F.countDistinct('outer_split').alias('n')).filter('n > 1').limit(1).count():
            raise ValueError('Group leakage')
        if full.filter("outer_split = 'train'").groupBy('group_id').agg(F.countDistinct('inner_split').alias('n')).filter('n > 1').limit(1).count():
            raise ValueError('Inner group leakage')
        full.groupBy('category_label', 'outer_split', 'inner_split').count().write.parquet(root + '/quality/split_distribution')
        train = full.filter("outer_split = 'train'").cache()
        test = full.filter("outer_split = 'test'").cache()
        inner = train.filter("inner_split = 'train'").cache()
        validation = train.filter("inner_split = 'test'").cache()
        counts = {'raw': raw_count, 'clean': clean_count, 'train': train.count(), 'test': test.count(), 'inner_train': inner.count(), 'validation': validation.count()}
        if min(counts.values()) == 0:
            raise ValueError('Empty split; need more observations per class')
        write_json(spark, root + '/quality/counts.json', counts)
        label_count = train.select('category_label').distinct().count()
        if not 2 <= label_count <= c['max_labels']:
            raise ValueError('Label count outside configured bounds')
        indexer = StringIndexer(inputCol='category_label', outputCol='label', stringOrderType='alphabetAsc', handleInvalid='error').fit(inner)
        labels = list(indexer.labels)
        if len(labels) != label_count:
            raise ValueError('Inner training missing a label')
        indexer.write().save(root + '/label_indexer')
        mapping = spark.createDataFrame([(float(i), x) for i, x in enumerate(labels)], ['label', 'category_label'])
        mapping.write.parquet(root + '/label_mapping')
        write_json(spark, root + '/labels.json', labels)
        inner = indexer.transform(inner)
        validation = indexer.transform(validation)
        train = indexer.transform(train)
        test = indexer.transform(test)
        results = []
        candidates = [(feature + '__' + algo, feature, algo) for feature in ('title', 'text', 'all') for algo in ('lr', 'nb')]
        for run_id, feature, algo in candidates:
            started = time.perf_counter()
            model = make_pipeline(feature, algo, c).fit(inner)
            pred = named_predictions(model.transform(validation), labels, run_id).cache()
            metrics, per, confusion = evaluate(pred, mapping)
            row = metrics.first().asDict()
            row.update(run_id=run_id, feature=feature, algorithm=algo, duration_seconds=time.perf_counter() - started)
            results.append(row)
            metrics.withColumn('run_id', F.lit(run_id)).write.parquet(root + '/validation/' + run_id)
            pred.unpersist()
        winner = sorted(results, key=lambda x: (-x['f1_weighted'], x['run_id']))[0]['run_id']
        # Winner is frozen before any test predictions are evaluated.
        write_json(spark, root + '/selection.json', {'winner': winner, 'metric': 'validation_f1_weighted', 'candidates': results})
        validation_metrics = spark.createDataFrame(results)
        validation_metrics.write.parquet(root + '/validation_metrics')
        test_metrics = []
        all_per, all_confusion = None, None
        for run_id, feature, algo in candidates:
            started = time.perf_counter()
            model = make_pipeline(feature, algo, c).fit(train)
            fit_seconds = time.perf_counter() - started
            path = root + '/models/' + run_id
            model.write().save(path)
            sample = test.orderBy('job_id').limit(32)
            before = model.transform(sample).select('job_id', 'prediction', 'probability')
            after = PipelineModel.load(path).transform(sample).select('job_id', 'prediction', 'probability')
            if before.exceptAll(after).limit(1).count() or after.exceptAll(before).limit(1).count():
                raise AssertionError('Reload predictions differ')
            pred = named_predictions(model.transform(test), labels, run_id).cache()
            if algo == 'nb' and pred.filter(F.exists(vector_to_array('features'), lambda x: x < 0)).limit(1).count():
                raise AssertionError('Naive Bayes features must be nonnegative')
            if pred.count() != counts['test']:
                raise AssertionError('Prediction count mismatch')
            metrics, per, confusion = evaluate(pred, mapping)
            row = metrics.first().asDict()
            row.update(run_id=run_id, feature=feature, algorithm=algo, selected=run_id == winner, fit_seconds=fit_seconds, evaluate_seconds=time.perf_counter() - started - fit_seconds)
            test_metrics.append(row)
            per = per.withColumn('run_id', F.lit(run_id))
            confusion = confusion.withColumn('run_id', F.lit(run_id))
            per.write.parquet(root + '/per_class/' + run_id)
            confusion.write.parquet(root + '/confusion/' + run_id)
            all_per = per if all_per is None else all_per.unionByName(per)
            all_confusion = confusion if all_confusion is None else all_confusion.unionByName(confusion)
            pred.select('job_id', 'source', 'job_title', 'location', 'posted_date', 'category_label', 'predicted_category', 'confidence', 'prob_json', 'run_id', 'predicted_at').write.parquet(root + '/predictions/' + run_id)
            pred.unpersist()
        metrics = spark.createDataFrame(test_metrics)
        metrics.write.parquet(root + '/metrics')
        distribution = full.groupBy('category_label', 'outer_split').count()
        tables = {'metrics': metrics, 'validation_metrics': validation_metrics, 'per_class': all_per, 'confusion': all_confusion, 'label_distribution': distribution}
        for name, table in tables.items():
            export_csv(spark, table, root + '/dashboard/' + name + '.csv')
        if args.dashboard_local:
            if not args.dashboard_local.startswith('file:///'):
                raise ValueError('--dashboard-local must be a file:/// WSL URI')
            reserve(spark, args.dashboard_local)
            for name, table in tables.items():
                export_csv(spark, table, args.dashboard_local.rstrip('/') + '/' + name + '.csv')
        write_json(spark, root + '/SUCCESS.json', {'winner': winner, 'counts': counts})
        print('Completed:', root, 'validation-selected winner:', winner)
    finally:
        spark.stop()


if __name__ == '__main__':
    main()
