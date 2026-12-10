import pandas as pd
import numpy as np

df = pd.read_csv('merged_jobs.csv', low_memory=False)
print('=== BASIC INFO ===')
print('Total rows:', len(df))
print('Distinct job_id:', df['job_id'].nunique())
print('Exact duplicate rows:', df.duplicated().sum())
print('Duplicate job_title + company_name + location:', df.duplicated(subset=['job_title', 'company_name', 'location']).sum())
print('Duplicate description:', df.duplicated(subset=['job_description']).sum())

print('\n=== EMPTY / PLACEHOLDER TEXT ===')
for col in ['job_title', 'company_name', 'location', 'job_description', 'job_requirements', 'job_responsibilities']:
    s = df[col].dropna().astype(str).str.strip().str.lower()
    placeholders = s.isin(['-', '--', 'none', 'null', 'n/a', 'nan', 'tidak ada', '']).sum()
    print(f"{col}: {placeholders} rows with placeholder/empty values")

print('\n=== SALARY STATS ===')
sal = df[df['has_salary'] == True][['salary_min', 'salary_max']]
print(sal.describe().to_string())

print('\n=== CATEGORY OTHER BREAKDOWN ===')
other_df = df[df['category_label'] == 'Other']
print('Top 15 scraped categories labeled as Other:')
print(other_df['category_scraped'].value_counts().head(15))

print('\n=== ENCODING / MOJIBAKE SAMPLES ===')
sample_mojibake = df[df['job_description'].astype(str).str.contains(r'\?|\xef\xbf\xbd', regex=True)]
print(f"Total rows with question marks / unicode replacement: {len(sample_mojibake)}")

