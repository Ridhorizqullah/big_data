"""Shared Spark transformations, persistence and evaluation."""
import json
from pyspark.sql import functions as F, Window
from pyspark.sql.types import StructType, StructField, StringType
from pyspark.ml import Pipeline
from pyspark.ml.feature import (SQLTransformer, RegexTokenizer, StopWordsRemover,
                               CountVectorizer, IDF, StringIndexer, OneHotEncoder,
                               VectorAssembler)
from pyspark.ml.classification import LogisticRegression, NaiveBayes
from pyspark.ml.functions import vector_to_array

COLUMNS = 'job_id source job_title company_name location job_type experience_level education_req salary_min salary_max has_salary job_requirements job_responsibilities job_description posted_date category_label category_scraped'.split()
CATS = ['location', 'job_type', 'experience_level', 'education_req']


def read_csv(spark, path):
    schema = StructType([StructField(c, StringType(), True) for c in COLUMNS])
    return (spark.read.schema(schema).option('header', True).option('enforceSchema', False)
            .option('multiLine', True).option('quote', '"').option('escape', '"')
            .option('mode', 'FAILFAST').csv(path))


def clean_sql(expr):
    expr = f"lower(coalesce({expr}, ''))"
    for pattern, replacement in [(r'https?://\S+|www\.\S+', ' '),
                                  ('<[^>]+>', ' '), ('&nbsp;|&amp;|&#[0-9]+;', ' '),
                                  (r'c\+\+', 'cplusplus'), ('c#', 'csharp'),
                                  (r'[^\p{L}\p{N}\s]', ' '), (r'\s+', ' ')]:
        # Spark SQL string literals need escaped backslashes.
        pattern = pattern.replace('\\', '\\\\')
        expr = f"regexp_replace({expr}, '{pattern}', '{replacement}')"
    return f'trim({expr})'


def prep_stage(feature='text'):
    desc = "CASE WHEN trim(coalesce(job_description,'')) <> '' THEN job_description ELSE concat_ws(' ', job_requirements, job_responsibilities) END"
    title = clean_sql('job_title')
    body = clean_sql(desc)
    model_text = title if feature == 'title' else f"concat_ws(' ', {title}, {body})"
    cats = ', '.join(f"coalesce(nullif(trim(lower({c})), ''), 'unknown') AS {c}_norm" for c in CATS)
    return SQLTransformer(statement=f'SELECT *, {model_text} AS model_text, {title} AS title_clean, {body} AS description_clean, {cats} FROM __THIS__')


def canonical(frame):
    frame = frame.withColumnRenamed('job_id', 'original_job_id')
    frame = frame.withColumn('source', F.when(F.trim(F.coalesce('source', F.lit(''))) == '', 'unknown').otherwise(F.lower(F.trim('source'))))
    prepared = prep_stage().transform(frame)
    # Global text dedup also prevents cross-source copies crossing the split.
    frame = prepared.withColumn('group_id', F.sha2(F.to_json(F.struct('title_clean', 'description_clean')), 256))
    frame = frame.withColumn('row_fingerprint', F.sha2(F.to_json(F.struct(*[F.col(c) for c in sorted(frame.columns)])), 256))
    return frame.drop('model_text', 'title_clean', 'description_clean', *[c + '_norm' for c in CATS])


def split(frame, fraction, seed, column):
    w = Window.partitionBy('category_label')
    order = w.orderBy(F.xxhash64('group_id', F.lit(seed)), 'group_id')
    size = F.count('*').over(w)
    n = F.when(size == 1, 1).otherwise(F.least(size - 1, F.greatest(F.lit(1), F.floor(size * fraction))))
    return frame.withColumn(column, F.when(F.row_number().over(order) <= n, 'train').otherwise('test'))


def make_pipeline(feature, algorithm, config):
    words = sorted(set(config['stopwords_list'] + StopWordsRemover.loadDefaultStopWords('english')))
    stages = [prep_stage(feature), RegexTokenizer(inputCol='model_text', outputCol='tokens', pattern=r'\s+', minTokenLength=1),
              StopWordsRemover(inputCol='tokens', outputCol='filtered', stopWords=words),
              CountVectorizer(inputCol='filtered', outputCol='tf', vocabSize=config['features']['vocab_size'], minDF=config['features']['min_df']),
              IDF(inputCol='tf', outputCol='tfidf')]
    features = ['tfidf']
    if feature == 'all':
        inputs = [c + '_norm' for c in CATS]
        indexed = [c + '_idx' for c in CATS]
        encoded = [c + '_ohe' for c in CATS]
        stages += [StringIndexer(inputCols=inputs, outputCols=indexed, handleInvalid='keep', stringOrderType='alphabetAsc'),
                   OneHotEncoder(inputCols=indexed, outputCols=encoded, handleInvalid='keep', dropLast=False)]
        features += encoded
    stages.append(VectorAssembler(inputCols=features, outputCol='features'))
    classifier = (LogisticRegression(family='multinomial', **config['lr']) if algorithm == 'lr'
                  else NaiveBayes(modelType='multinomial', **config['nb']))
    return Pipeline(stages=stages + [classifier])


def named_predictions(frame, labels, run_id):
    names = F.array(*[F.lit(x) for x in labels])
    probs = vector_to_array('probability')
    return (frame.withColumn('predicted_category', F.element_at(names, F.col('prediction').cast('int') + 1))
            .withColumn('confidence', F.array_max(probs))
            .withColumn('prob_json', F.to_json(F.map_from_arrays(names, probs)))
            .withColumn('run_id', F.lit(run_id)).withColumn('predicted_at', F.current_timestamp()))


def evaluate(predictions, mapping):
    confusion = predictions.groupBy('category_label', 'predicted_category').count()
    actual = confusion.groupBy('category_label').agg(F.sum('count').alias('support'))
    predicted = confusion.groupBy('predicted_category').agg(F.sum('count').alias('predicted_count')).withColumnRenamed('predicted_category', 'category_label')
    tp = confusion.filter(F.col('category_label') == F.col('predicted_category')).select('category_label', F.col('count').alias('tp'))
    per = mapping.select('category_label').join(actual, 'category_label', 'left').join(predicted, 'category_label', 'left').join(tp, 'category_label', 'left').fillna(0)
    per = (per.withColumn('precision', F.when(F.col('predicted_count') > 0, F.col('tp') / F.col('predicted_count')).otherwise(0.0))
           .withColumn('recall', F.when(F.col('support') > 0, F.col('tp') / F.col('support')).otherwise(0.0)))
    per = per.withColumn('f1', F.when(F.col('precision') + F.col('recall') > 0, 2 * F.col('precision') * F.col('recall') / (F.col('precision') + F.col('recall'))).otherwise(0.0))
    metrics = per.agg((F.sum('tp') / F.sum('support')).alias('accuracy'), F.avg('f1').alias('f1_macro'),
                      (F.sum(F.col('f1') * F.col('support')) / F.sum('support')).alias('f1_weighted'),
                      (F.sum(F.col('precision') * F.col('support')) / F.sum('support')).alias('precision_weighted'),
                      (F.sum(F.col('recall') * F.col('support')) / F.sum('support')).alias('recall_weighted'))
    return metrics, per, confusion


def filesystem(spark, path):
    p = spark._jvm.org.apache.hadoop.fs.Path(path)
    return p.getFileSystem(spark._jsc.hadoopConfiguration()), p


def reserve(spark, root):
    fs, p = filesystem(spark, root)
    if fs.exists(p):
        raise FileExistsError(root + ' already exists; choose a new version')
    if not fs.mkdirs(p):
        raise OSError('Could not create ' + root)


def write_json(spark, path, value):
    fs, p = filesystem(spark, path)
    stream = fs.create(p, False)
    try:
        stream.write(bytearray(json.dumps(value, ensure_ascii=True, indent=2).encode('utf-8')))
    finally:
        stream.close()


def export_csv(spark, frame, path):
    temp = path + '.parts'
    frame.coalesce(1).write.option('header', True).csv(temp)
    fs, dest = filesystem(spark, path)
    if fs.exists(dest):
        raise FileExistsError(path)
    _, folder = filesystem(spark, temp)
    parts = fs.globStatus(spark._jvm.org.apache.hadoop.fs.Path(temp + '/part-*.csv'))
    if len(parts) != 1 or not fs.rename(parts[0].getPath(), dest):
        raise OSError('Single CSV rename failed: ' + path)
    fs.delete(folder, True)
