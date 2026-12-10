# Klasifikasi lowongan — PySpark / HDFS

## Peringatan data dan interpretasi

**Provenance `category_label` belum diverifikasi. Semua metrik mengukur kesesuaian terhadap label yang disediakan, BUKAN ground truth tervalidasi.** CSV merged merupakan data campuran; jangan menyebut seluruhnya Glints atau memakai label terisi sebagai bukti validitas. Profil awal yang diberikan: 78.604 baris, 13 label terisi, `job_id` unik, seluruh `source` kosong. Pipeline menghitung ulang profil aktual dan menetapkan sumber kosong `unknown`, tidak menebak platform. Audit asal label dan kemungkinan label otomatis/heuristik diperlukan sebelum klaim akurasi dunia nyata.

`prd.md` dan `produksi.md` adalah rancangan awal yang tetap dipertahankan. Implementasi ini mengikuti keadaan merged CSV sekarang, bukan asumsi Glints-only dalam rancangan. Tidak menginstal/mengubah Hadoop, mengunggah ulang raw, atau mengubah CSV. Belum ada klaim hasil enam run sampai pipeline benar-benar dijalankan.

## Lingkungan dan menjalankan

Jalankan seluruh runtime di WSL, bukan Python Windows. Baseline: Python **3.10**, PySpark **3.5.3**, Hadoop yang sudah tersedia, Java **8u504**. Spark 3.5 mendukung Java 8 update >=371 (juga Java 11/17); Java 8u504 memenuhi batas update tersebut. Pastikan `JAVA_HOME`, `HADOOP_CONF_DIR`, NameNode dan DataNode sudah benar. HDFS pseudo-distributed + `local[2]` adalah satu mesin, bukan cluster multi-mesin.

```bash
cd '/mnt/e/semester 7/big data/tugas akhir'
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
java -version
python --version
hdfs dfs -ls hdfs://localhost:9000/data/raw/merged/merged_jobs.csv
export PYSPARK_PYTHON="$(pwd)/.venv/bin/python"
spark-submit --master 'local[2]' --driver-memory 4g \
  src/run_pipeline.py --config config/settings.json \
  --output hdfs://localhost:9000/output/jobs_baseline_v1
```

Sesuaikan RAM lewat `--driver-memory` dan parallelisme lewat `--master`. Bila memakai `spark-submit` instalasi terpisah, pastikan versinya 3.5.3 dan Python worker memakai venv yang sama. Tidak ada master/memory hardcode di aplikasi.

Opsional tambahkan `--dashboard-local 'file:///mnt/e/semester 7/big data/tugas akhir/dashboard_v1'`. Direktori ini harus belum ada. Hanya agregat dashboard kecil yang diekspor ke filesystem lokal melalui Hadoop FileSystem Spark; bukan seluruh dataset. URI dengan spasi harus dikutip oleh shell.

**Root output tidak boleh ada.** Semua artefak di bawah satu root HDFS berversi; tidak ada overwrite. Kegagalan meninggalkan root parsial untuk diagnosis. Gunakan versi baru, jangan memakai hasil tanpa `SUCCESS.json`. Jangan menjalankan dua proses ke root yang sama; pemeriksaan keberadaan bukan mekanisme lock terdistribusi.

## Konfigurasi dan skema

`config/settings.json` memusatkan input/output, seed, rasio split, vocabulary, stopwords, parallelisme SQL dan hiperparameter. Path stopwords relatif terhadap berkas konfigurasi. `stopwords_id.txt` adalah daftar manual baseline proyek, **bukan referensi linguistik otoritatif**, digabung daftar English bawaan Spark; salinan resolved ada dalam `config.json` output.

CSV wajib memiliki header dan urutan 17 kolom seperti `merged_jobs.csv`:

```
job_id,source,job_title,company_name,location,job_type,experience_level,education_req,salary_min,salary_max,has_salary,job_requirements,job_responsibilities,job_description,posted_date,category_label,category_scraped
```

Semua kolom dibaca string, header divalidasi, multiline/double-quoted CSV didukung, malformed record gagal (`FAILFAST`). Untuk CSV baru, lakukan mapping eksplisit ke skema ini sebelum inferensi; kolom yang tidak tersedia harus tetap hadir sebagai kosong. Konversi Excel dan menebak mapping JobStreet tidak termasuk implementasi ini. Label kosong ditolak dari supervised training dan disimpan untuk audit; inferensi tidak membutuhkan label terisi.

## Metodologi

1. Simpan profil missing values/sumber mentah, normalisasi sumber kosong menjadi unknown. Teks asli dipertahankan pada data processed. Deskripsi memakai `job_description` jika berisi; jika kosong memakai requirements + responsibilities, tidak menggandakan ketiganya.
2. SQLTransformer normalisasi lowercase, URL, HTML, sebagian entitas HTML, C++ → cplusplus, C# → csharp, simbol dan whitespace. Ini bukan parser HTML lengkap, bukan stemming. Teks fitur tidak memakai perusahaan, gaji, tanggal, sumber atau label.
3. Dedup **global berdasarkan hash serialisasi judul+deskripsi normal** agar salinan lintas sumber tidak menyeberang split. Label mayoritas, seri alfabetis. Representatif diprioritaskan dari label pemenang lalu SHA256 semua kolom; baris identik sepenuhnya ekuivalen. Konflik dan jumlah grup duplikat disimpan. `job_id = group_id` SHA256 stabil menggantikan ID raw; ID raw tersimpan `original_job_id`. Atribut terstruktur tidak menentukan identitas duplikat. Baris semua teks kosong tergabung menjadi satu grup (terlihat dalam audit).
4. Split stratified tetap sekitar 80/20 per label memakai urutan `xxhash64(group_id,seed)`, tie ID. Singleton train-only; kelas >=2 minimal satu train/test. Train dibagi lagi sekitar 80/20 dengan seed+1. Semua assignment dan data split disimpan, diperiksa ID unik dan tidak ada grup lintas split. Kelas kecil mungkin tidak punya dukungan validation/test; metrik per kelas tetap menampilkannya. Dataset terlalu kecil hingga seluruh validation/test kosong gagal jelas.
5. Enam kandidat: **title, text (judul+deskripsi), all (teks+lokasi/jenis/pengalaman/pendidikan)** × **LR multinomial, NB multinomial**. CountVectorizer+IDF, StringIndexer/OHE terstruktur fit hanya inner-train saat seleksi. Tidak ada scaling negatif: TF-IDF dan OHE nonnegative, pemeriksaan tambahan NB tersedia. `min_df=2` mungkin perlu diturunkan untuk smoke dataset kecil; vocabulary kosong menyebabkan kegagalan, bukan fallback diam-diam.
6. Pilih maksimum **weighted F1 validation**, tie `run_id` alfabetis. Pilihan dibekukan sebelum menyentuh evaluasi test. Refit setiap enam pipeline pada full outer train, evaluasi enam test untuk perbandingan, **bukan memilih ulang dengan test**. Mengubah parameter setelah melihat test membatalkan status holdout. Hyperparameter tetap, tidak ada pencarian grid tambahan.
7. Label indexer alphabetAsc dipelajari inner-train yang dijamin mencakup setiap label train oleh kebijakan split. Mapping eksternal ini dipakai identik saat refit/inferensi. Setiap model tersimpan lengkap: SQL text prep, tokenizer, stopwords, vocabulary, IDF, categorical indexers/OHE bila all, assembler dan classifier. Label target bukan tahap model inferensi.
8. Accuracy, precision/recall weighted, weighted F1, macro F1, per-class precision/recall/F1/support/predicted_count, confusion bernama. **Macro mencakup seluruh label train**, zero denominator → 0. Confusion adalah format long sparse: kombinasi yang tidak muncul berarti count 0. Tidak ada collect dataset besar; hanya mapping label bounded, satu baris agregat per kandidat dan metadata kecil.

Split deterministik untuk dataset/config yang sama; urutan komputasi floating point Spark bisa berbeda antarmesin/versi, sehingga bukan jaminan model bit-identical. Keunikan input ID bukan dasar dedup atau kebocoran.

## Artefak

- `config.json`, `provenance.json`, `quality/*`, `processed/`
- `splits/data/`, `splits/assignments/`, `label_indexer/`, `label_mapping/`, `labels.json`
- `validation_metrics/`, `selection.json` (winner dan enam nilai validation)
- `models/{feature}__{lr|nb}/` — complete PipelineModel refit
- `metrics/`, `per_class/{run}/`, `confusion/{run}/`, `predictions/{run}/`
- `dashboard/{metrics,validation_metrics,per_class,confusion,label_distribution}.csv`
- `SUCCESS.json` — ditulis hanya setelah semua tahap selesai

Parquet/model adalah **direktori Spark**, bukan file tunggal. CSV dashboard adalah **file tunggal nyata**: hanya agregat kecil coalesce(1), part file di-rename melalui Hadoop filesystem; tidak ada pandas/toPandas. Confidence = maksimum skor probabilitas model, bukan jaminan benar atau kalibrasi. `prob_json` memetakan nama semua kelas ke probabilitas memakai fungsi built-in Spark, tanpa Python UDF.

Dashboard Tableau: perbandingan enam weighted F1 (tampilkan penanda selected), F1 per kelas, confusion bernama, distribusi label dengan penjelasan asal label belum tervalidasi. Jangan campur distribusi label input dengan distribusi prediksi seolah sama jenisnya. Tinjau PII/lisensi sebelum Tableau Public; utamakan agregat.

## Inferensi tanpa fitting

```bash
spark-submit --master 'local[2]' --driver-memory 4g src/predict.py \
  --artifacts hdfs://localhost:9000/output/jobs_baseline_v1 \
  --input hdfs://localhost:9000/data/raw/new/canonical_jobs.csv \
  --output hdfs://localhost:9000/output/jobs_predictions_v1
```

Memuat winner validation yang telah refit beserta labels, tidak memanggil fit. Menyimpan semua baris input (tidak dedup), original ID, source unknown bila kosong, nama kelas, confidence, prob_json dan timestamp; jumlah prediksi diperiksa. ID inferensi hash seluruh baris sehingga baris identik memiliki ID sama dan tetap dipertahankan. Output agregat kategori/lokasi/bulan tersedia sebagai direktori Parquet. Bulan inferensi memakai 7 karakter awal posted_date: **input tanggal harus ISO YYYY-MM-DD** untuk interpretasi tren; nilai tanggal tidak valid perlu dibersihkan upstream. Distribusi prediksi bukan evaluasi akurasi lintas platform. Unknown kategori terstruktur ditangani `handleInvalid=keep`; mapping sumber/Excel, audit kategori unseen terperinci dan validasi tanggal lengkap belum tersedia.

## Tes dan batas verifikasi

```bash
python -m unittest discover -s tests -v
python -m compileall -q src tests
```

Tes stdlib mencakup konfigurasi/default/hyperparameter tanpa membutuhkan PySpark. Saat pipeline nyata berjalan, pemeriksaan mencakup ID, group crossing, split tidak kosong, label coverage, jumlah prediksi, nonnegativity NB dan kesamaan prediksi+probabilitas sebelum/sesudah reload pada sampel deterministik maksimal 32 baris per model. Tes ini bukan pengganti integration test Spark/HDFS; jalankan perintah produksi untuk membuktikan end-to-end. Tidak ada hasil metrik yang direkayasa, dan tidak ada klaim pipeline sudah lulus eksekusi HDFS bila runtime belum tersedia. Durasi fit final mencakup feature+classifier fit; durasi evaluate mencakup save/reload check/predict/metrics, bukan seluruh export. Eksperimen sensitivitas tanpa dedup dan dashboard workbook Tableau merupakan pekerjaan lanjutan, bukan artefak yang diklaim selesai.
