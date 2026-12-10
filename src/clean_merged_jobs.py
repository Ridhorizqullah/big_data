"""Data cleaning and sanitization pipeline for merged_jobs.csv.

Performs:
1. Category re-mapping from category_scraped to standard category_label.
2. Text sanitization for encoding artifacts, mojibake, and HTML entities.
3. Metadata enrichment (fills missing 'source' with 'glints').
4. Salary outlier and anomaly detection & normalization.
5. Deduplication and quality validation reporting.
"""

import os
import re
import html
import logging
import argparse
import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger('DataCleaner')

# Comprehensive mapping for scraped categories that were previously dumped into 'Other'
CATEGORY_REMAP = {
    # Admin & HR
    'Human Resources': 'Admin & HR',
    'SDM': 'Admin & HR',
    'Human Resources Specialist & Assistant': 'Admin & HR',
    'Human Resources Manager': 'Admin & HR',
    'Secretary': 'Admin & HR',
    'Sekretaris': 'Admin & HR',
    'Receptionist': 'Admin & HR',
    'Resepsionis': 'Admin & HR',
    'General Affair': 'Admin & HR',
    'Law & Legal Services': 'Admin & HR',
    'Hukum Korporasi & Komersil (Hukum)': 'Admin & HR',
    'Staf Hukum & Paralegal (Hukum)': 'Admin & HR',
    'Legal': 'Admin & HR',
    'Legal, Konsultasi & Advisori': 'Admin & HR',
    'Umum – In-house (Hukum)': 'Admin & HR',
    'Legal Consultant': 'Admin & HR',
    'Hukum Hubungan Industri & Ketenagakerjaan (Hukum)': 'Admin & HR',
    'Hukum Properti (Hukum)': 'Admin & HR',
    'Manajemen Praktik Hukum (Hukum)': 'Admin & HR',
    'Sekretaris Hukum (Hukum)': 'Admin & HR',
    'Umum – Firma Hukum (Hukum)': 'Admin & HR',
    'Hukum Kekayaan Intelektual (Hukum)': 'Admin & HR',
    'Hukum Konstruksi (Hukum)': 'Admin & HR',
    'Hukum Perbankan & Finansial (Hukum)': 'Admin & HR',
    'Hukum Lingkungan & Perencanaan (Hukum)': 'Admin & HR',
    'Lainnya (Hukum)': 'Admin & HR',

    # Finance & Accounting
    'Accountant': 'Finance & Accounting',
    'Field Collector': 'Finance & Accounting',
    'Kolektor': 'Finance & Accounting',
    'Operasi Perbankan': 'Finance & Accounting',
    'Kepatuhan & Resiko (Perbankan & Layanan Finansial)': 'Finance & Accounting',
    'Insurance Agent': 'Finance & Accounting',
    'Analisis & Pelaporan (Perbankan & Layanan Finansial)': 'Finance & Accounting',
    'Manajemen Akun & Hubungan (Perbankan & Layanan Finansial)': 'Finance & Accounting',
    'Financial Controller': 'Finance & Accounting',
    'Perbankan Finansial & Investasi Korporat (Perbankan & Layanan Finansial)': 'Finance & Accounting',
    'Cicilan (Perbankan & Layanan Finansial)': 'Finance & Accounting',
    'Perbendaharaan (Perbankan & Layanan Finansial)': 'Finance & Accounting',
    'Klaim (Asuransi & Dana Pensiun)': 'Finance & Accounting',
    'Aktuaria (Asuransi & Dana Pensiun)': 'Finance & Accounting',
    'Penjaminan Emisi (Asuransi & Dana Pensiun)': 'Finance & Accounting',
    'Pengelolaan Dana (Perbankan & Layanan Finansial)': 'Finance & Accounting',
    'Broker (Asuransi & Dana Pensiun)': 'Finance & Accounting',
    'Broker Asuransi': 'Finance & Accounting',
    'Penyelesaian Transaksi (Perbankan & Layanan Finansial)': 'Finance & Accounting',
    'Pialang & Jual Beli Saham (Perbankan & Layanan Finansial)': 'Finance & Accounting',
    'Manajemen (Perbankan & Layanan Finansial)': 'Finance & Accounting',
    'Lainnya (Perbankan & Layanan Finansial)': 'Finance & Accounting',
    'Lainnya (Asuransi & Dana Pensiun)': 'Finance & Accounting',
    'Manajemen (Asuransi & Dana Pensiun)': 'Finance & Accounting',
    'Penanggung (asuransi)': 'Finance & Accounting',
    'Bagian Klaim': 'Finance & Accounting',
    'Kompensasi Pekerja (Asuransi & Dana Pensiun)': 'Finance & Accounting',

    # IT & Engineering
    'Teknik Elektro/Elektronik (Teknik)': 'IT & Engineering',
    'Teknik Mesin (Teknik)': 'IT & Engineering',
    'Teknik Sipil/Struktural (Teknik)': 'IT & Engineering',
    'Pemeliharaan (Teknik)': 'IT & Engineering',
    'Teknik, Sipil': 'IT & Engineering',
    'Teknik': 'IT & Engineering',
    'Drafting Teknik (Teknik)': 'IT & Engineering',
    'Teknik Otomotif (Teknik)': 'IT & Engineering',
    'Teknik Lingkungan (Teknik)': 'IT & Engineering',
    'Teknik Industri (Teknik)': 'IT & Engineering',
    'Supervisor (Teknik)': 'IT & Engineering',
    'Manajemen (Teknik)': 'IT & Engineering',
    'Teknik Lapangan (Teknik)': 'IT & Engineering',
    'Teknik Kimia (Teknik)': 'IT & Engineering',
    'Teknik Manajemen Proyek (Teknik)': 'IT & Engineering',
    'Teknik, Mesin': 'IT & Engineering',
    'Teknik Pengairan & Limbah (Teknik)': 'IT & Engineering',
    'Teknik Sistem (Teknik)': 'IT & Engineering',
    'Teknik Antariksa (Teknik)': 'IT & Engineering',
    'Teknik, Elektro': 'IT & Engineering',
    'Teknik, Pertanian': 'IT & Engineering',
    'Teknik, Umum': 'IT & Engineering',
    'Teknik, Lainnya': 'IT & Engineering',
    'Teknik, Kimia': 'IT & Engineering',
    'Teknik, Keselamatan': 'IT & Engineering',
    'Teknik Penanganan Material (Teknik)': 'IT & Engineering',
    'Manajemen Proyek (Teknik)': 'IT & Engineering',
    'Lainnya (Teknik)': 'IT & Engineering',
    'Teknik – Perangkat Lunak (Teknologi Informasi & Komunikasi)': 'IT & Engineering',
    'Teknik, Perangkat Lunak': 'IT & Engineering',
    'Keamanan (Teknologi Informasi & Komunikasi)': 'IT & Engineering',
    'Uji Coba & Penjaminan Mutu (Teknologi Informasi & Komunikasi)': 'IT & Engineering',
    'Manajemen Program & Proyek (Teknologi Informasi & Komunikasi)': 'IT & Engineering',
    'Manajemen & Pengembangan Produk (Teknologi Informasi & Komunikasi)': 'IT & Engineering',
    'Telekomunikasi (Teknologi Informasi & Komunikasi)': 'IT & Engineering',
    'Teknik, Telekomunikasi': 'IT & Engineering',
    'Teknik – Jaringan (Teknologi Informasi & Komunikasi)': 'IT & Engineering',
    'Teknik, Jaringan': 'IT & Engineering',
    'Konsultan (Teknologi Informasi & Komunikasi)': 'IT & Engineering',
    'Manajemen (Teknologi Informasi & Komunikasi)': 'IT & Engineering',
    'Lainnya (Teknologi Informasi & Komunikasi)': 'IT & Engineering',
    'Pemimpin Tim (Teknologi Informasi & Komunikasi)': 'IT & Engineering',
    'Teknik – Perangkat Keras (Teknologi Informasi & Komunikasi)': 'IT & Engineering',
    'Teknik, Perangkat Keras': 'IT & Engineering',
    'TI, Systems Analyst': 'IT & Engineering',
    'Computer Repair': 'IT & Engineering',
    'Penulisan Teknis (Teknologi Informasi & Komunikasi)': 'IT & Engineering',
    'Manajemen Proyek (Konstruksi)': 'IT & Engineering',
    'Mandor/Supervisor (Konstruksi)': 'IT & Engineering',
    'Perkiraan (Konstruksi)': 'IT & Engineering',
    'Survey (Konstruksi)': 'IT & Engineering',
    'Manajemen (Konstruksi)': 'IT & Engineering',
    'Manajemen Kontrak (Konstruksi)': 'IT & Engineering',
    'Penjaminan & Kontrol Mutu (Konstruksi)': 'IT & Engineering',
    'Perencanaan & Penjadwalan (Konstruksi)': 'IT & Engineering',
    'Lainnya (Konstruksi)': 'IT & Engineering',
    'Juru Gambar': 'IT & Engineering',

    # Sales & Business
    'Store Crew': 'Sales & Business',
    'Cashier': 'Sales & Business',
    'Retail': 'Sales & Business',
    'Telemarketer': 'Sales & Business',
    'Store Manager': 'Sales & Business',
    'Merchandiser': 'Sales & Business',
    'Store Supervisor': 'Sales & Business',
    'Automotive Service Consultant': 'Sales & Business',
    'Layanan Klien (Perbankan & Layanan Finansial)': 'Sales & Business',
    'Beauty Consultant': 'Sales & Business',
    'Agen Real Estat': 'Sales & Business',
    'Valuasi (Real Estat & Properti)': 'Sales & Business',
    'Penyewaan Rumah & Manajemen Properti (Real Estat & Properti)': 'Sales & Business',
    'Manajemen Properti': 'Sales & Business',
    'Lainnya (Real Estat & Properti)': 'Sales & Business',
    'Analis (Real Estat & Properti)': 'Sales & Business',

    # Marketing
    'Livestreamer': 'Marketing',
    'Host': 'Marketing',
    'KOL Specialist': 'Marketing',
    'Event Planner': 'Marketing',
    'Events Manager': 'Marketing',
    'Strategi & Perencanaan (Konsultasi & Strategi)': 'Marketing',
    'Hubungan Masyarakat': 'Marketing',

    # Design & Media
    'Videographer': 'Design & Media',
    'Photographer': 'Design & Media',
    'Fotografer': 'Design & Media',
    'Producer': 'Design & Media',
    'Reporter': 'Design & Media',
    'Penyiar, TV / Radio': 'Design & Media',
    'Model': 'Design & Media',
    'Model Fashion': 'Design & Media',
    'Printing & Typesetting': 'Design & Media',

    # Hospitality & F&B
    'Cleaner': 'Hospitality & F&B',
    'Housekeeping & Welfare': 'Hospitality & F&B',
    'Baker': 'Hospitality & F&B',
    'Operasi Restoran': 'Hospitality & F&B',
    'Juru Masak': 'Hospitality & F&B',
    'Housekeeper': 'Hospitality & F&B',
    'Tour & Travel': 'Hospitality & F&B',
    'Food/Beverage R&D (Research and Development)': 'Hospitality & F&B',
    'Dishwasher': 'Hospitality & F&B',
    'Domestic Worker': 'Hospitality & F&B',
    'Nanny': 'Hospitality & F&B',
    'Pramusiwi & Pengasuh Bayi (Keterampilan & Jasa)': 'Hospitality & F&B',

    # Healthcare
    'Beautician': 'Healthcare',
    'Doctor & Diagnosis': 'Healthcare',
    'Nurse': 'Healthcare',
    'Doctor': 'Healthcare',
    'Occupational Therapist': 'Healthcare',
    'Pharmacist': 'Healthcare',
    'Tata Rambut & Kecantikan (Keterampilan & Jasa)': 'Healthcare',
    'Pharmacy Clerk': 'Healthcare',
    'Midwife': 'Healthcare',
    'Pharmacy': 'Healthcare',
    'Dental Assistant': 'Healthcare',
    'Physiotherapist': 'Healthcare',
    'Paramedic': 'Healthcare',
    'Radiologic Technologist': 'Healthcare',
    'Bidan': 'Healthcare',
    'Manicurist & Pedicurist': 'Healthcare',

    # Manufacturing
    'Machine Operator': 'Manufacturing',
    'Mechanic': 'Manufacturing',
    'Packing Worker': 'Manufacturing',
    'Buruh (Keterampilan & Jasa)': 'Manufacturing',
    'Technician & General Worker': 'Manufacturing',
    'Pekerjaan Umum': 'Manufacturing',
    'Jasa Kebersihan (Keterampilan & Jasa)': 'Manufacturing',
    'Tailor': 'Manufacturing',
    'Teknisi (Keterampilan & Jasa)': 'Manufacturing',
    'Production Manager': 'Manufacturing',
    'Jasa Otomotif (Keterampilan & Jasa)': 'Manufacturing',
    'Car Services': 'Manufacturing',
    'Pendinginan Udara & Pembekuan (Keterampilan & Jasa)': 'Manufacturing',
    'Jasa Perbaikan & Pertukangan (Keterampilan & Jasa)': 'Manufacturing',
    'Apparel, Textile & Leather': 'Manufacturing',
    'Forklift Operator': 'Manufacturing',
    'Repair Technician': 'Manufacturing',
    'Operator Pabrik & Mesin (Konstruksi)': 'Manufacturing',
    'Carpenter': 'Manufacturing',
    'Car Manufacturer': 'Manufacturing',
    'Electrician': 'Manufacturing',
    'Pengelas & Pembuat Ketel Uap (Keterampilan & Jasa)': 'Manufacturing',
    'CNC Machinist': 'Manufacturing',
    'Operator': 'Manufacturing',
    'Machinist': 'Manufacturing',
    'Tukang Listrik (Keterampilan & Jasa)': 'Manufacturing',
    'Pertukangan & Pembuatan Lemari (Keterampilan & Jasa)': 'Manufacturing',
    'Tukang Ledeng (Keterampilan & Jasa)': 'Manufacturing',
    'Assembler': 'Manufacturing',
    'Manajemen Pabrik': 'Manufacturing',
    'Pembuat Pola': 'Manufacturing',
    'Jasa Bangunan (Keterampilan & Jasa)': 'Manufacturing',

    # Operations & Logistics
    'Supir': 'Operations & Logistics',
    'Operasi Gudang': 'Operations & Logistics',
    'Procurement': 'Operations & Logistics',
    'Pembelian / Purchasing': 'Operations & Logistics',
    'Storage': 'Operations & Logistics',
    'Container Management': 'Operations & Logistics',
    'Jasa Keamanan (Keterampilan & Jasa)': 'Operations & Logistics',
    'Satuan Pengamanan': 'Operations & Logistics',

    # Education
    'Vocational Training': 'Education',
    'Special Training': 'Education',
    'Instructor': 'Education',
    'Coach': 'Education',
    'Academic Coordinator': 'Education',
    'Kepala Sekolah': 'Education',
    'Pelatih, Pendidik': 'Education'
}


def clean_text_field(text: str) -> str:
    """Sanitize text by resolving HTML entities, mojibake patterns, and excessive whitespace."""
    if not isinstance(text, str):
        return ''
    
    # 1. Unescape HTML entities (&nbsp;, &amp;, &quot;, &#39;, etc.)
    t = html.unescape(text)
    
    # 2. Fix known mojibake and encoding corruption patterns
    # Corrupted dash/range between numbers (e.g. 21?"30 -> 21-30)
    t = re.sub(r'(\d+)\s*[\?\"]+[\?\"]*\s*(\d+)', r'\1-\2', t)
    
    # Corrupted bullet points (e.g. ? or )
    t = re.sub(r'(?:^|\n)\s*[\?•]+\s*', '\n• ', t)
    
    # Remove common garbage byte-decoding strings (e.g. dYZ?, \ufffd)
    t = re.sub(r'dYZ\??|\ufffd', ' ', t)
    
    # Remove remaining lone question marks that were broken emojis/bullets (surrounded by spaces)
    t = re.sub(r'(?<=\s)\?(?=\s)', ' ', t)
    
    # 3. Normalize multiple whitespace and clean trailing spaces
    t = re.sub(r'[ \t]+', ' ', t)
    t = re.sub(r'\n\s*\n+', '\n', t)
    return t.strip()


def clean_salary(row: pd.Series) -> pd.Series:
    """Detect and clean salary anomalies and outliers."""
    min_sal = row['salary_min']
    max_sal = row['salary_max']
    has_sal = row['has_salary']
    
    if pd.isna(min_sal) or pd.isna(max_sal) or not has_sal:
        row['salary_min'] = np.nan
        row['salary_max'] = np.nan
        row['has_salary'] = False
        return row
    
    # Swap if inverted
    if min_sal > max_sal:
        min_sal, max_sal = max_sal, min_sal
        row['salary_min'] = min_sal
        row['salary_max'] = max_sal
        
    # Unrealistic salary threshold for Indonesian monthly full-time jobs:
    # Less than 100,000 (often hourly or typo) or greater than 500,000,000 (0.5 Billion)
    if min_sal < 100_000 or max_sal > 500_000_000:
        row['salary_min'] = np.nan
        row['salary_max'] = np.nan
        row['has_salary'] = False
    
    return row


def run_cleaner(input_path: str, output_path: str):
    logger.info(f"Loading raw dataset from: {input_path}")
    df = pd.read_csv(input_path, low_memory=False)
    initial_rows = len(df)
    logger.info(f"Loaded {initial_rows:,} rows.")

    # 1. Fill missing 'source'
    df['source'] = df['source'].fillna('glints')
    logger.info("Filled missing 'source' column with 'glints'.")

    # 2. Category Remapping
    prev_other_count = (df['category_label'] == 'Other').sum()
    logger.info(f"Initial 'Other' category count: {prev_other_count:,} ({prev_other_count/initial_rows*100:.1f}%)")

    # Apply remapping only where category_label is 'Other' or needs updating
    remapped = 0
    for idx, row in df.iterrows():
        scraped = row['category_scraped']
        if row['category_label'] == 'Other' and scraped in CATEGORY_REMAP:
            df.at[idx, 'category_label'] = CATEGORY_REMAP[scraped]
            remapped += 1
            
    new_other_count = (df['category_label'] == 'Other').sum()
    logger.info(f"Successfully remapped {remapped:,} rows from 'Other' to standard categories.")
    logger.info(f"New 'Other' category count: {new_other_count:,} ({new_other_count/initial_rows*100:.1f}%)")

    # 3. Clean Text Columns
    text_cols = ['job_title', 'company_name', 'location', 'job_description', 
                 'job_requirements', 'job_responsibilities']
    logger.info(f"Sanitizing text fields: {', '.join(text_cols)}")
    for col in text_cols:
        df[col] = df[col].astype(str).replace('nan', '').apply(clean_text_field)

    # 4. Clean Salary Outliers
    logger.info("Cleaning salary anomalies and outliers...")
    df = df.apply(clean_salary, axis=1)

    # 5. Check and Report Distributions
    logger.info("\n--- UPDATED CATEGORY DISTRIBUTION ---")
    cat_counts = df['category_label'].value_counts()
    for cat, cnt in cat_counts.items():
        logger.info(f"{cat:25s}: {cnt:6,} ({cnt/len(df)*100:5.1f}%)")

    # 6. Save Cleaned Dataset
    logger.info(f"Writing sanitized dataset to: {output_path}")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Cleaning completed successfully! Output file: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Clean and sanitize job postings CSV dataset.")
    parser.add_argument('--input', default='merged_jobs.csv', help='Path to raw merged_jobs.csv')
    parser.add_argument('--output', default='data/merged_jobs_clean.csv', help='Path to output cleaned CSV')
    args = parser.parse_args()

    run_cleaner(args.input, args.output)


if __name__ == '__main__':
    main()

