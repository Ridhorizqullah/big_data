"""Training 6 kandidat (LR/NB x title/text/all) pada data cleaned_v2,
dengan protokol sama seperti baseline: seleksi argmax weighted-F1 di val,
refit di train+val, evaluasi di test. Output: metrics_v2.csv + ringkasan."""
import time, json, sys, os
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType
from pyspark.ml import Pipeline
from pyspark.ml.feature import (RegexTokenizer, StopWordsRemover, CountVectorizer,
                                IDF, StringIndexer, OneHotEncoder, VectorAssembler, NGram,
                                SQLTransformer)
from pyspark.ml.classification import LogisticRegression, NaiveBayes
from pyspark.ml.functions import vector_to_array

DATA = sys.argv[1] if len(sys.argv) > 1 else 'data/cleaned_v2/merged_jobs_clean_v2.csv'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'artifacts_v2'
DOMAIN_STOP = ('pekerjaan deskripsi kualifikasi tanggung jawab pt cv perusahaan kami anda '
               'akan memiliki mampu melakukan bekerja minimal tahun pengalaman pendidikan baik tim').split()

spark = (SparkSession.builder.appName('train-v2')
         .config('spark.driver.memory', '8g')
         .config('spark.sql.shuffle.partitions', '8').getOrCreate())
spark.sparkContext.setLogLevel('WARN')

df = spark.read.option('header', True).option('multiLine', True) \
     .option('quote', '"').option('escape', '"').csv(DATA) \
     .fillna({'title_clean': '', 'desc_clean': '', 'skills_clean': '', 'resp_clean': '',
              'model_text': '', 'title_level': 'none', 'location': '', 'job_type': '',
              'experience_level': '', 'education_req': ''})

for c in ['location', 'job_type', 'experience_level', 'education_req', 'title_level']:
    df = df.withColumn(c + '_n', F.when(F.trim(F.coalesce(c, F.lit(''))) == '', 'unknown')
                                   .otherwise(F.lower(F.trim(c))))

indexer = StringIndexer(inputCol='category_label', outputCol='label',
                        stringOrderType='alphabetAsc').fit(df)
labels = list(indexer.labels)
mapping = spark.createDataFrame([(float(i), x) for i, x in enumerate(labels)],
                                ['label', 'category_label'])
df = indexer.transform(df)

# Class weighting: bobot = total / (n_kelas * support_kelas)
# membantu kelas kecil (Other, CS, Design) tanpa mengubah data.
class_counts = {r['category_label']: r['n'] for r in
                df.groupBy('category_label').agg(F.count('*').alias('n')).collect()}
_total = sum(class_counts.values()); _k = len(class_counts)
wmap = {l: _total / (_k * n) for l, n in class_counts.items()}
wexpr = F.create_map(*[F.lit(x) for kv in wmap.items() for x in kv])
df = df.withColumn('class_weight', wexpr[F.col('category_label')])
# gabungkan dengan label_confidence (soft weighting)
df = df.withColumn('weight', F.col('class_weight') * F.coalesce(F.col('label_confidence').cast('double'), F.lit(1.0)))

train = df.filter(F.col('split') == 'train').cache()
val = df.filter(F.col('split') == 'val').cache()
test = df.filter(F.col('split') == 'test').cache()
print('rows train/val/test:', train.count(), val.count(), test.count())

CATS = ['location_n', 'job_type_n', 'experience_level_n', 'education_req_n', 'title_level_n']

def build(feature, algo):
    stops = sorted(set(DOMAIN_STOP + StopWordsRemover.loadDefaultStopWords('english')))
    tok = RegexTokenizer(inputCol='model_text' if feature != 'title' else 'title_clean',
                         outputCol='tokens', pattern=r'\s+', minTokenLength=1)
    sw = StopWordsRemover(inputCol='tokens', outputCol='uni', stopWords=stops)
    ng = NGram(n=2, inputCol='uni', outputCol='bi')
    cat = SQLTransformer(statement='SELECT *, concat(uni, bi) AS filtered FROM __THIS__')
    stages = [tok, sw, ng, cat,
              CountVectorizer(inputCol='filtered', outputCol='tf', vocabSize=20000, minDF=3),
              IDF(inputCol='tf', outputCol='tfidf')]
    feats = ['tfidf']
    if feature == 'all':
        idx = [c.replace('_n', '_idx') for c in CATS]
        ohe = [c.replace('_n', '_ohe') for c in CATS]
        stages += [StringIndexer(inputCols=CATS, outputCols=idx, handleInvalid='keep',
                                 stringOrderType='alphabetAsc'),
                   OneHotEncoder(inputCols=idx, outputCols=ohe, handleInvalid='keep', dropLast=False)]
        feats += ohe
    stages.append(VectorAssembler(inputCols=feats, outputCol='features'))
    clf = (LogisticRegression(family='multinomial', maxIter=100, regParam=0.1,
                              weightCol='weight')
           if algo == 'lr' else NaiveBayes(modelType='multinomial', smoothing=1.0,
                                           weightCol='weight'))
    stages.append(clf)
    return Pipeline(stages=stages)

def evaluate(pred, mapping):
    conf = pred.groupBy('category_label', F.col('predicted_category').alias('pc')).count()
    act = conf.groupBy('category_label').agg(F.sum('count').alias('support'))
    prd = conf.groupBy('pc').agg(F.sum('count').alias('predicted_count')) \
              .withColumnRenamed('pc', 'category_label')
    tp = conf.filter(F.col('category_label') == F.col('pc')) \
             .select('category_label', F.col('count').alias('tp'))
    per = mapping.select('category_label').join(act, 'category_label', 'left') \
        .join(prd, 'category_label', 'left').join(tp, 'category_label', 'left').fillna(0)
    per = per.withColumn('precision', F.when(F.col('predicted_count') > 0, F.col('tp') / F.col('predicted_count')).otherwise(0.0)) \
             .withColumn('recall', F.when(F.col('support') > 0, F.col('tp') / F.col('support')).otherwise(0.0))
    per = per.withColumn('f1', F.when(F.col('precision') + F.col('recall') > 0,
                         2 * F.col('precision') * F.col('recall') / (F.col('precision') + F.col('recall'))).otherwise(0.0))
    m = per.agg((F.sum('tp') / F.sum('support')).alias('accuracy'), F.avg('f1').alias('f1_macro'),
                (F.sum(F.col('f1') * F.col('support')) / F.sum('support')).alias('f1_weighted'))
    return m, per

def named(pred, labels):
    names = F.array(*[F.lit(x) for x in labels])
    return pred.withColumn('predicted_category',
                           F.element_at(names, F.col('prediction').cast('int') + 1))

candidates = [('title', 'lr'), ('title', 'nb'), ('text', 'lr'), ('text', 'nb'), ('all', 'lr'), ('all', 'nb')]

print('=== TAHAP 1: seleksi di validation ===')
val_rows = []
fitted = {}
for feat, algo in candidates:
    rid = f'{feat}__{algo}'
    p = build(feat, algo)
    mdl = p.fit(train)
    pred = named(mdl.transform(val), labels).cache()
    m, _ = evaluate(pred, mapping)
    r = m.first().asDict(); r.update(run_id=rid)
    val_rows.append(r)
    print(f"  {rid:12s} acc={r['accuracy']:.4f} wF1={r['f1_weighted']:.4f} mF1={r['f1_macro']:.4f}", flush=True)
    pred.unpersist()

winner = max(val_rows, key=lambda r: (r['f1_weighted'], r['run_id']))['run_id']
print('WINNER (val):', winner)

print('=== TAHAP 2: refit train+val, evaluasi test ===')
trainval = train.unionByName(val)
test_rows = []
for feat, algo in candidates:
    rid = f'{feat}__{algo}'
    t0 = time.time()
    mdl = build(feat, algo).fit(trainval)
    pred = named(mdl.transform(test), labels).cache()
    m, per = evaluate(pred, mapping)
    r = m.first().asDict(); r.update(run_id=rid, selected=(rid == winner),
                                     fit_seconds=round(time.time() - t0, 2))
    test_rows.append((r, per))
    print(f"  {rid:12s} acc={r['accuracy']:.4f} wF1={r['f1_weighted']:.4f} mF1={r['f1_macro']:.4f}", flush=True)
    pred.unpersist()

os.makedirs(OUT, exist_ok=True)
import csv as _csv
with open(f'{OUT}/metrics_v2.csv', 'w', newline='') as f:
    w = _csv.DictWriter(f, fieldnames=['run_id', 'accuracy', 'f1_weighted', 'f1_macro', 'selected', 'fit_seconds'])
    w.writeheader()
    for r, _ in test_rows: w.writerow(r)
win = [x for x in test_rows if x[0]['run_id'] == winner][0]
win[1].toPandas().to_csv(f'{OUT}/per_class_v2.csv', index=False)
with open(f'{OUT}/SUCCESS_v2.json', 'w') as f:
    json.dump({'winner': winner, 'test_weighted_f1': win[0]['f1_weighted'],
               'test_accuracy': win[0]['accuracy']}, f, indent=2)
print('[output]', OUT)
spark.stop()
