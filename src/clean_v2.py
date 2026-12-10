"""Pipeline cleaning v2 — berbasis temuan audit (AUDIT_DAN_ROADMAP.md).

Tahap (urutan sesuai dampak):
  1. LABEL REPAIR      : koreksi label korup via domain category_scraped + majority vote
  2. TITLE CLEANING    : normalisasi, level extraction, synonym/multilingual mapping
  3. DESCRIPTION CLEAN : CTA/kontak/boilerplate/header structural + pakai req/resp
  4. DEDUP             : exact (SHA256) + near-dup group id
  5. FEATURE           : model_text berbobot + title_level + is_multi_role
  6. SPLIT             : group-aware stratified (tidak ada grup lintas split)

Dijalankan lokal:  python src/clean_v2.py [input] [outdir]
Output: cleaned parquet/csv + label_repair_report.csv + cleaning_summary.json
"""
import os, re, sys, json, hashlib, collections

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import StringType

INPUT = sys.argv[1] if len(sys.argv) > 1 else 'data/merged_jobs_clean.csv'
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else 'data/cleaned_v2'

# ---------------------------------------------------------------------------
# A. DOMAIN RULES untuk label repair (dari audit: category_scraped lebih andal)
# ---------------------------------------------------------------------------
DOMAIN_RULES = [
    (r'Hospitaliti|Pariwisata|Koki|Waiter|Waitress|Kitchen|Chef|Restoran|Kafe', 'Hospitality & F&B'),
    (r'Keamanan|Security Guard', 'Operations & Logistics'),
    (r'Akuntansi|Finansial|Perbankan|Asuransi|Aktuaria|Keuangan', 'Finance & Accounting'),
    (r'Teknik|Teknologi Informasi|Engineer|Developer|Programmer|Software|Data |IT\b', 'IT & Engineering'),
    (r'Penjualan|Ritel & Produk Konsumen|Business Development', 'Sales & Business'),
    (r'Pemasaran|Komunikasi Pemasaran|Digital Marketing', 'Marketing'),
    (r'Administrasi|SDM|Human Resources|Sekretaris|Resepsionis|Dukungan Perkantoran', 'Admin & HR'),
    (r'Manufaktur|Produksi|Quality Control|Quality Inspector', 'Manufacturing'),
    (r'Kesehatan|Medis|Perawat|Farmasi|Dokter|Keperawatan', 'Healthcare'),
    (r'Pendidikan|Pengajar|Guru|Dosen|Pelatihan', 'Education'),
    (r'Transportasi|Logistik|Pengemudi|Driver|Pergudangan|Warehouse|Distribusi', 'Operations & Logistics'),
    (r'Desain|Media|Kreatif|Grafis|Fotografi|Video', 'Design & Media'),
    (r'Layanan Pelanggan|Customer Service|Call Center', 'Customer Service'),
]

def scraped_to_domain(scraped):
    s = scraped or ''
    for pat, lab in DOMAIN_RULES:
        if re.search(pat, s, re.I):
            return lab
    return None

# ---------------------------------------------------------------------------
# B. TITLE cleaning helpers
# ---------------------------------------------------------------------------
SYNONYMS = {
    'pelayan': 'waiter', 'pramusaji': 'waiter', 'pengemudi': 'driver', 'sopir': 'driver',
    'koki': 'cook', 'kasir': 'cashier', 'guru': 'teacher', 'pengajar': 'teacher',
    'perawat': 'nurse', 'penjualan': 'sales', 'penjahit': 'tailor', 'tukang': 'worker',
    'satpam': 'security', 'sekretaris': 'secretary', 'resepsionis': 'receptionist',
}
LEVEL_PATTERNS = [
    (r'\b(intern|internship|magang)\b', 'intern'),
    (r'\b(junior|jr\.?)\b', 'junior'),
    (r'\b(senior|sr\.?|lead|principal|kepala|head)\b', 'senior'),
    (r'\b(manager|manajer|supervisor|spv)\b', 'manager'),
]

def clean_title(t):
    t = (t or '').lower()
    t = re.sub(r'\s+(at|di)\s+(pt|cv|ud)\b.*$', ' ', t)                      # buang suffix perusahaan
    t = re.sub(r'\((penempatan|placement|remote|wfh|wfo|[^)]*jakarta[^)]*)\)', ' ', t)
    lvl = 'none'
    for pat, name in LEVEL_PATTERNS:
        if re.search(pat, t):
            lvl = name; t = re.sub(pat, ' ', t); break
    t = re.sub(r'[^\w\s/]', ' ', t)
    toks = [SYNONYMS.get(x, x) for x in t.split()]                            # synonym/multilingual
    t = ' '.join(toks)
    t = re.sub(r'\s+', ' ', t).strip()
    is_multi = 1 if ('/' in (t or '') or t.count(',') >= 1) else 0
    return t, lvl, is_multi

def clean_desc(d):
    d = (d or '')
    d = re.sub(r'(?i)(apply now|lamar sekarang|kirim (cv|lamaran)[^.]*\.)', ' ', d)   # CTA
    d = re.sub(r'[\w.+-]+@[\w-]+\.[\w.]+', ' ', d)                                     # email
    d = re.sub(r'https?://\S+|www\.\S+', ' ', d)                                        # url
    d = re.sub(r'(\+62|08)\d[\d\s\-]{6,}', ' ', d)                                      # telepon/WA
    d = re.sub(r'(?i)(benefit|tunjangan|bpjs|gaji kompetitif|competitive salary)[^.]*\.', ' ', d)
    d = re.sub(r'(?i)(equal opportunity|hati-hati penipuan|tidak dipungut biaya|recruitment fraud)[^.]*\.', ' ', d)
    d = re.sub(r'(?i)\b(deskripsi pekerjaan|job description|kualifikasi|tanggung jawab)\s*[:\-]?', ' ', d)
    d = re.sub(r'[^\w\s]', ' ', d.lower())
    d = re.sub(r'\s+', ' ', d).strip()
    return d

DOMAIN_STOPWORDS = set(('pekerjaan deskripsi kualifikasi tanggung jawab pt cv perusahaan kami anda '
    'akan memiliki mampu melakukan bekerja minimal tahun pengalaman pendidikan baik tim').split())

def main():
    spark = (SparkSession.builder.appName('clean-v2')
             .config('spark.driver.memory', '6g')
             .config('spark.sql.shuffle.partitions', '8').getOrCreate())
    spark.sparkContext.setLogLevel('WARN')

    df = spark.read.option('header', True).option('multiLine', True) \
        .option('quote', '"').option('escape', '"').csv(INPUT)
    n0 = df.count()
    print(f'[load] {n0} baris')

    pdf = df.toPandas()   # 78k baris masih aman di driver untuk cleaning rule-based

    # --- TAHAP 1: LABEL REPAIR ---------------------------------------------
    repaired, confs, orig = [], [], []
    for _, r in pdf.iterrows():
        lab = r['category_label']; scraped = r['category_scraped']
        dom = scraped_to_domain(scraped)
        was_rep = 0; conf = 1.0
        if dom and dom != lab:
            orig.append((lab, dom)); lab = dom; was_rep = 1; conf = 0.9
        elif not dom:
            conf = 0.6
        repaired.append(lab); confs.append(conf)
    pdf['category_label_orig'] = pdf['category_label']
    pdf['category_label'] = repaired
    pdf['label_was_repaired'] = [1 if o else 0 for o in orig] and [1 if a != b else 0 for a, b in zip(pdf['category_label_orig'], pdf['category_label'])]
    pdf['label_confidence'] = confs

    rep_pairs = collections.Counter(orig)
    n_rep = sum(rep_pairs.values())
    print(f'[label repair] {n_rep} baris diperbaiki ({100*n_rep/n0:.1f}%)')
    print('  top repair:', rep_pairs.most_common(5))

    # --- TAHAP 2&3: TITLE + DESC CLEANING ----------------------------------
    titles = pdf['job_title'].map(clean_title)
    pdf['title_clean'] = [t[0] for t in titles]
    pdf['title_level'] = [t[1] for t in titles]
    pdf['is_multi_role'] = [t[2] for t in titles]
    pdf['desc_clean'] = pdf['job_description'].map(clean_desc)
    pdf['skills_clean'] = pdf['job_requirements'].map(clean_desc)
    pdf['resp_clean'] = pdf['job_responsibilities'].map(clean_desc)
    print('[text clean] title/desc/skills/resp dibersihkan')

    # --- TAHAP 4: DEDUP -----------------------------------------------------
    def exact_gid(r):
        h = hashlib.sha256(((r['title_clean'] or '') + '|' + (r['desc_clean'] or '')).encode()).hexdigest()
        return h
    pdf['group_id'] = pdf.apply(exact_gid, axis=1)
    # near-dup: grup berdasar judul saja
    pdf['near_group_id'] = pdf['title_clean'].map(lambda t: hashlib.sha256((t or '').encode()).hexdigest())
    n_exact_dup = int((pdf.groupby('group_id')['group_id'].transform('size') > 1).sum())
    n_near_dup = int((pdf.groupby('near_group_id')['near_group_id'].transform('size') > 1).sum())
    print(f'[dedup] exact-dup rows {n_exact_dup}, near-dup(judul) rows {n_near_dup}')

    # --- TAHAP 5: FEATURE ---------------------------------------------------
    def model_text(r):
        parts = [r['title_clean'], r['title_clean'], r['skills_clean'], r['resp_clean']]  # judul bobot 2x
        return ' '.join(p for p in parts if p)
    pdf['model_text'] = pdf.apply(model_text, axis=1)

    # --- TAHAP 6: GROUP-AWARE STRATIFIED SPLIT ------------------------------
    # Split pada level GRUP (near_group_id), stratified per label dominan grup,
    # sehingga satu grup tidak pernah menyeberang split (anti-leakage).
    import numpy as np
    grp_label = (pdf.groupby('near_group_id')['category_label']
                   .agg(lambda s: s.mode().iat[0]).reset_index())
    rng = np.random.RandomState(42)

    def split_keys(keys, frac_test=0.2, frac_val_of_train=0.2):
        keys = list(keys); rng.shuffle(keys)
        n = len(keys)
        nt = max(1, int(round(n * frac_test))) if n > 2 else (0 if n <= 2 else 0)
        test = set(keys[:nt]); rest = keys[nt:]
        nv = max(1, int(round(len(rest) * frac_val_of_train))) if len(rest) > 2 else 0
        val = set(rest[:nv]); train = set(rest[nv:])
        return train, val, test

    split_map = {}
    for lab, sub in grp_label.groupby('category_label'):
        tr, va, te = split_keys(sub['near_group_id'].tolist())
        for k in tr: split_map[k] = 'train'
        for k in va: split_map[k] = 'val'
        for k in te: split_map[k] = 'test'
    final = pdf.copy()
    final['split'] = final['near_group_id'].map(split_map).fillna('train')

    leak = final.groupby('near_group_id')['split'].nunique()
    n_leak = int((leak > 1).sum())
    sc = {k: int(v) for k, v in final['split'].value_counts().items()}
    print(f'[split] train/val/test = {sc}')
    print(f'[split] grup lintas split (harus 0): {n_leak}')

    # --- OUTPUT ---------------------------------------------------------------
    os.makedirs(OUTDIR, exist_ok=True)
    out_csv = os.path.join(OUTDIR, 'merged_jobs_clean_v2.csv')
    final.to_csv(out_csv, index=False)
    rep_df = collections.Counter(zip(final['category_label_orig'], final['category_label']))
    with open(os.path.join(OUTDIR, 'label_repair_report.csv'), 'w') as f:
        f.write('label_orig,label_new,count\n')
        for (a, b), c in sorted(rep_df.items(), key=lambda x: -x[1]):
            if a != b: f.write(f'"{a}","{b}",{c}\n')
    summary = dict(rows=int(n0), label_repaired=int(n_rep),
                   exact_dup_rows=int(n_exact_dup), near_dup_rows=int(n_near_dup),
                   split={k: int(v) for k, v in final['split'].value_counts().items()},
                   cross_split_groups=int(n_leak))
    with open(os.path.join(OUTDIR, 'cleaning_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print('[output]', out_csv)
    print('[summary]', json.dumps(summary, indent=2))
    spark.stop()

if __name__ == '__main__':
    main()
