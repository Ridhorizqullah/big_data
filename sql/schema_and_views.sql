-- ============================================================================
-- SUPABASE POSTGRESQL SCHEMA & TABLEAU ANALYTICS VIEWS
-- Proyek: Klasifikasi Kategori Lowongan Kerja (PySpark + Streamlit + Tableau)
-- ============================================================================

-- 1. Referensi Kategori (13 Kategori Aktual termasuk 'Other')
CREATE TABLE IF NOT EXISTS job_categories (
    category_id SERIAL PRIMARY KEY,
    category_name VARCHAR(100) UNIQUE NOT NULL,
    model_label_index INT UNIQUE NOT NULL,
    description TEXT
);

-- 2. Versi Model
CREATE TABLE IF NOT EXISTS model_versions (
    version_id SERIAL PRIMARY KEY,
    version_tag VARCHAR(50) NOT NULL,
    algorithm VARCHAR(50) NOT NULL,
    is_primary BOOLEAN DEFAULT FALSE,
    hyperparameters JSONB DEFAULT '{}'::jsonb,
    artifact_path TEXT,
    trained_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (version_tag, algorithm)
);

-- 3. Evaluasi Model (terpisah dari data operasional)
CREATE TABLE IF NOT EXISTS model_evaluations (
    eval_id SERIAL PRIMARY KEY,
    version_id INT REFERENCES model_versions(version_id) ON DELETE CASCADE,
    dataset_split VARCHAR(20) DEFAULT 'test',
    accuracy DOUBLE PRECISION NOT NULL,
    top2_accuracy DOUBLE PRECISION,
    weighted_precision DOUBLE PRECISION NOT NULL,
    weighted_recall DOUBLE PRECISION NOT NULL,
    weighted_f1 DOUBLE PRECISION NOT NULL,
    training_time_sec DOUBLE PRECISION,
    inference_time_sec DOUBLE PRECISION,
    per_class_report JSONB,
    confusion_matrix JSONB,
    evaluated_at TIMESTAMPTZ DEFAULT NOW()
);

-- 4. Riwayat Batch Jobs
CREATE TABLE IF NOT EXISTS batch_jobs (
    batch_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    file_name VARCHAR(255) NOT NULL,
    total_rows INT NOT NULL CHECK (total_rows >= 0),
    processed_rows INT DEFAULT 0 CHECK (processed_rows >= 0),
    status VARCHAR(30) NOT NULL CHECK (status IN ('pending', 'processing', 'completed', 'failed')),
    algorithm_used VARCHAR(50),
    error_message TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);

-- 5. Lowongan Pekerjaan (Operasional + Baseline)
CREATE TABLE IF NOT EXISTS job_postings (
    job_id VARCHAR(128) PRIMARY KEY,
    job_title TEXT NOT NULL,
    job_description TEXT,
    skills_raw TEXT,
    location VARCHAR(150),
    job_type VARCHAR(50),
    salary_min DOUBLE PRECISION,
    salary_max DOUBLE PRECISION,
    posted_date DATE,
    source VARCHAR(50) DEFAULT 'user_input',
    actual_category_id INT REFERENCES job_categories(category_id),
    is_multi_role SMALLINT DEFAULT 0 CHECK (is_multi_role IN (0, 1)),
    label_confidence DOUBLE PRECISION CHECK (label_confidence IS NULL OR (label_confidence >= 0 AND label_confidence <= 1)),
    batch_id UUID REFERENCES batch_jobs(batch_id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 6. Normalisasi Skills per Lowongan (mencegah fan-out pada Tableau)
CREATE TABLE IF NOT EXISTS job_skills (
    id BIGSERIAL PRIMARY KEY,
    job_id VARCHAR(128) REFERENCES job_postings(job_id) ON DELETE CASCADE,
    skill_name VARCHAR(120) NOT NULL,
    UNIQUE (job_id, skill_name)
);

-- 7. Hasil Prediksi
CREATE TABLE IF NOT EXISTS job_predictions (
    prediction_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id VARCHAR(128) REFERENCES job_postings(job_id) ON DELETE CASCADE,
    predicted_category_id INT REFERENCES job_categories(category_id) NOT NULL,
    confidence DOUBLE PRECISION CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),
    algorithm VARCHAR(50) NOT NULL,
    version_id INT REFERENCES model_versions(version_id) ON DELETE SET NULL,
    is_correct BOOLEAN,
    predicted_at TIMESTAMPTZ DEFAULT NOW()
);

-- ============================================================================
-- INDEXES
-- ============================================================================
CREATE INDEX IF NOT EXISTS idx_job_postings_source ON job_postings(source);
CREATE INDEX IF NOT EXISTS idx_job_postings_location ON job_postings(location);
CREATE INDEX IF NOT EXISTS idx_job_postings_created_at ON job_postings(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_job_predictions_job_id ON job_predictions(job_id);
CREATE INDEX IF NOT EXISTS idx_job_predictions_cat ON job_predictions(predicted_category_id);
CREATE INDEX IF NOT EXISTS idx_job_predictions_time ON job_predictions(predicted_at DESC);
CREATE INDEX IF NOT EXISTS idx_job_skills_name ON job_skills(skill_name);

-- ============================================================================
-- ROW LEVEL SECURITY (RLS)
-- ============================================================================
ALTER TABLE job_categories ENABLE ROW LEVEL SECURITY;
ALTER TABLE model_versions ENABLE ROW LEVEL SECURITY;
ALTER TABLE model_evaluations ENABLE ROW LEVEL SECURITY;
ALTER TABLE batch_jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE job_postings ENABLE ROW LEVEL SECURITY;
ALTER TABLE job_skills ENABLE ROW LEVEL SECURITY;
ALTER TABLE job_predictions ENABLE ROW LEVEL SECURITY;

-- Kebijakan Read-Only untuk anon/authenticated (Tableau & Dashboard Viewer)
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE policyname = 'Allow public read job_categories') THEN
        CREATE POLICY "Allow public read job_categories" ON job_categories FOR SELECT USING (true);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE policyname = 'Allow public read model_versions') THEN
        CREATE POLICY "Allow public read model_versions" ON model_versions FOR SELECT USING (true);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE policyname = 'Allow public read model_evaluations') THEN
        CREATE POLICY "Allow public read model_evaluations" ON model_evaluations FOR SELECT USING (true);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE policyname = 'Allow public read batch_jobs') THEN
        CREATE POLICY "Allow public read batch_jobs" ON batch_jobs FOR SELECT USING (true);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE policyname = 'Allow public read job_postings') THEN
        CREATE POLICY "Allow public read job_postings" ON job_postings FOR SELECT USING (true);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE policyname = 'Allow public read job_skills') THEN
        CREATE POLICY "Allow public read job_skills" ON job_skills FOR SELECT USING (true);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE policyname = 'Allow public read job_predictions') THEN
        CREATE POLICY "Allow public read job_predictions" ON job_predictions FOR SELECT USING (true);
    END IF;
END $$;

-- ============================================================================
-- SQL VIEWS UNTUK TABLEAU
-- ============================================================================

-- View 1: Distribusi Kategori (Aktual vs Prediksi Terbaru per Lowongan)
CREATE OR REPLACE VIEW vw_job_category_distribution AS
WITH latest_pred AS (
    SELECT DISTINCT ON (job_id) job_id, predicted_category_id, predicted_at
    FROM job_predictions
    ORDER BY job_id, predicted_at DESC
)
SELECT
    jc_pred.category_name AS predicted_category,
    jc_act.category_name AS actual_category,
    jp.source,
    COUNT(jp.job_id) AS total_jobs
FROM job_postings jp
LEFT JOIN latest_pred lp ON jp.job_id = lp.job_id
LEFT JOIN job_categories jc_pred ON lp.predicted_category_id = jc_pred.category_id
LEFT JOIN job_categories jc_act ON jp.actual_category_id = jc_act.category_id
GROUP BY 1, 2, 3;

-- View 2: Top Skills berdasarkan Kategori Prediksi
CREATE OR REPLACE VIEW vw_top_skills AS
WITH latest_pred AS (
    SELECT DISTINCT ON (job_id) job_id, predicted_category_id
    FROM job_predictions
    ORDER BY job_id, predicted_at DESC
)
SELECT
    js.skill_name,
    COALESCE(jc.category_name, 'Unclassified') AS category_name,
    COUNT(DISTINCT js.job_id) AS job_count
FROM job_skills js
LEFT JOIN latest_pred lp ON js.job_id = lp.job_id
LEFT JOIN job_categories jc ON lp.predicted_category_id = jc.category_id
GROUP BY js.skill_name, category_name;

-- View 3: Ringkasan Prediksi Operasional
CREATE OR REPLACE VIEW vw_prediction_summary AS
SELECT
    p.prediction_id,
    jp.job_id,
    jp.job_title,
    jp.source,
    jp.location,
    jp.job_type,
    jp.salary_min,
    jp.salary_max,
    jp.is_multi_role,
    jp.label_confidence,
    jc_act.category_name AS actual_category,
    jc_pred.category_name AS predicted_category,
    p.confidence,
    p.algorithm,
    p.is_correct,
    p.predicted_at
FROM job_predictions p
JOIN job_postings jp ON p.job_id = jp.job_id
JOIN job_categories jc_pred ON p.predicted_category_id = jc_pred.category_id
LEFT JOIN job_categories jc_act ON jp.actual_category_id = jc_act.category_id;

-- View 4: Performa Evaluasi Model
CREATE OR REPLACE VIEW vw_model_performance AS
SELECT
    mv.version_tag,
    mv.algorithm,
    mv.is_primary,
    me.dataset_split,
    me.accuracy,
    me.top2_accuracy,
    me.weighted_precision,
    me.weighted_recall,
    me.weighted_f1,
    me.training_time_sec,
    me.inference_time_sec,
    me.evaluated_at
FROM model_evaluations me
JOIN model_versions mv ON me.version_id = mv.version_id;

-- View 5: Distribusi Lokasi Lowongan
CREATE OR REPLACE VIEW vw_job_location_distribution AS
WITH latest_pred AS (
    SELECT DISTINCT ON (job_id) job_id, predicted_category_id
    FROM job_predictions
    ORDER BY job_id, predicted_at DESC
)
SELECT
    COALESCE(NULLIF(TRIM(jp.location), ''), 'Unknown') AS location,
    COALESCE(jc.category_name, 'Unclassified') AS predicted_category,
    COUNT(jp.job_id) AS total_jobs
FROM job_postings jp
LEFT JOIN latest_pred lp ON jp.job_id = lp.job_id
LEFT JOIN job_categories jc ON lp.predicted_category_id = jc.category_id
GROUP BY 1, 2;

-- View 6: Tren Prediksi Berdasarkan Waktu
CREATE OR REPLACE VIEW vw_prediction_trends AS
SELECT
    DATE_TRUNC('day', p.predicted_at)::DATE AS prediction_date,
    jc.category_name AS predicted_category,
    p.algorithm,
    COUNT(*) AS total_predictions,
    AVG(p.confidence) AS avg_confidence
FROM job_predictions p
JOIN job_categories jc ON p.predicted_category_id = jc.category_id
GROUP BY 1, 2, 3;
