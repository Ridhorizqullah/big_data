# -*- coding: utf-8 -*-
"""Turunkan kolom provinsi dari teks lokasi (kota/kecamatan) untuk peta Tableau.
Output: tableau_exports/job_province_distribution.csv
"""
import os
import re

import pandas as pd

PROVINCES = [
    "Aceh", "Sumatera Utara", "Sumatera Barat", "Riau", "Kepulauan Riau", "Jambi", "Sumatera Selatan",
    "Bangka Belitung", "Bengkulu", "Lampung", "Jakarta Raya", "Banten", "Jawa Barat", "Jawa Tengah",
    "DI Yogyakarta", "Jawa Timur", "Bali", "Nusa Tenggara Barat", "Nusa Tenggara Timur",
    "Kalimantan Barat", "Kalimantan Tengah", "Kalimantan Selatan", "Kalimantan Timur", "Kalimantan Utara",
    "Sulawesi Utara", "Gorontalo", "Sulawesi Tengah", "Sulawesi Barat", "Sulawesi Selatan",
    "Sulawesi Tenggara", "Maluku", "Maluku Utara", "Papua", "Papua Barat",
]

# kata kunci (lowercase) -> provinsi; urutan penting (yang spesifik dulu)
KEYWORDS = [
    ("tebet", "Jakarta Raya"), ("cilandak", "Jakarta Raya"), ("grogol", "Jakarta Raya"), ("sawah besar", "Jakarta Raya"),
    ("ciracas", "Jakarta Raya"), ("palmerah", "Jakarta Raya"), ("kramatjati", "Jakarta Raya"), ("tambora", "Jakarta Raya"),
    ("duren sawit", "Jakarta Raya"), ("pesanggrahan", "Jakarta Raya"), ("cipayung", "Jakarta Raya"),
    ("karawaci", "Banten"), ("ciputat", "Banten"), ("pakuhaji", "Banten"), ("curug", "Banten"), ("pondok aren", "Banten"),
    ("klojen", "Jawa Timur"), ("lowokwaru", "Jawa Timur"), ("dau", "Jawa Timur"), ("driyorejo", "Jawa Timur"),
    ("suko manunggal", "Jawa Timur"), ("genteng", "Jawa Timur"), ("prigen", "Jawa Timur"), ("tegalsari", "Jawa Timur"),
    ("wiyung", "Jawa Timur"), ("tenggilis", "Jawa Timur"), ("nganjuk", "Jawa Timur"), ("jombang", "Jawa Timur"),
    ("kencong", "Jawa Timur"), ("gunung putri", "Jawa Barat"), ("jatisampurna", "Jawa Barat"), ("tambun", "Jawa Barat"),
    ("tapos", "Jawa Barat"), ("babakan madang", "Jawa Barat"), ("cimanggis", "Jawa Barat"), ("megamendung", "Jawa Barat"),
    ("tarumajaya", "Jawa Barat"), ("sukajadi", "Jawa Barat"), ("lengkong", "Jawa Barat"), ("pancoran mas", "Jawa Barat"),
    ("kesambi", "Jawa Barat"), ("cipedes", "Jawa Barat"), ("cibodas", "Banten"), ("pesantren", "Jawa Timur"),
    ("mengwi", "Bali"), ("sukawati", "Bali"), ("blahbatuh", "Bali"), ("klungkung", "Bali"), ("jembrana", "Bali"), ("bangli", "Bali"),
    ("kartasura", "Jawa Tengah"), ("karanganyar", "Jawa Tengah"), ("sragen", "Jawa Tengah"), ("gatak", "Jawa Tengah"),
    ("ngaliyan", "Jawa Tengah"), ("kebakkramat", "Jawa Tengah"), ("jaten", "Jawa Tengah"), ("pedurungan", "Jawa Tengah"),
    ("banyumanik", "Jawa Tengah"), ("sukoharjo", "Jawa Tengah"), ("banjarsari", "Jawa Tengah"), ("serengan", "Jawa Tengah"),
    ("mantrijeron", "DI Yogyakarta"), ("percut sei tuan", "Sumatera Utara"), ("lubuk baja", "Kepulauan Riau"),
    ("way halim", "Lampung"), ("guguak panjang", "Sumatera Barat"),
    ("jakarta", "Jakarta Raya"), ("penjaringan", "Jakarta Raya"), ("kebayoran", "Jakarta Raya"),
    ("kelapa gading", "Jakarta Raya"), ("grogol petamburan", "Jakarta Raya"), ("cengkareng", "Jakarta Raya"),
    ("taman sari", "Jakarta Raya"), ("kembangan", "Jakarta Raya"), ("tanah abang", "Jakarta Raya"),
    ("kebon jeruk", "Jakarta Raya"), ("tanjung priok", "Jakarta Raya"), ("kelapa dua", "Jakarta Raya"),
    ("mampang", "Jakarta Raya"), ("jagakarsa", "Jakarta Raya"), ("pasar minggu", "Jakarta Raya"),
    ("menteng", "Jakarta Raya"), ("kalideres", "Jakarta Raya"), ("gambir", "Jakarta Raya"),
    ("jatinegara", "Jakarta Raya"), ("pulogadung", "Jakarta Raya"), ("setiabudi", "Jakarta Raya"),
    ("tangerang", "Banten"), ("kosambi", "Banten"), ("cipondoh", "Banten"), ("pagedangan", "Banten"),
    ("serpong", "Banten"), ("cilegon", "Banten"), ("serang", "Banten"), ("banten", "Banten"),
    ("denpasar", "Bali"), ("kuta", "Bali"), ("badung", "Bali"), ("gianyar", "Bali"), ("ubud", "Bali"),
    ("tabanan", "Bali"), ("canggu", "Bali"), ("bali", "Bali"),
    ("sleman", "DI Yogyakarta"), ("mlati", "DI Yogyakarta"), ("ngaglik", "DI Yogyakarta"),
    ("bantul", "DI Yogyakarta"), ("yogyakarta", "DI Yogyakarta"), ("kapanewon", "DI Yogyakarta"),
    ("bekasi", "Jawa Barat"), ("cikarang", "Jawa Barat"), ("bandung", "Jawa Barat"), ("coblong", "Jawa Barat"),
    ("bojongloa", "Jawa Barat"), ("depok", "Jawa Barat"), ("bogor", "Jawa Barat"), ("karawang", "Jawa Barat"),
    ("cimahi", "Jawa Barat"), ("cirebon", "Jawa Barat"), ("sukabumi", "Jawa Barat"), ("beji", "Jawa Barat"),
    ("surabaya", "Jawa Timur"), ("sidoarjo", "Jawa Timur"), ("malang", "Jawa Timur"), ("sawahan", "Jawa Timur"),
    ("dukuh pakis", "Jawa Timur"), ("gubeng", "Jawa Timur"), ("sukolilo", "Jawa Timur"),
    ("lakarsantri", "Jawa Timur"), ("gresik", "Jawa Timur"), ("kediri", "Jawa Timur"),
    ("semarang", "Jawa Tengah"), ("laweyan", "Jawa Tengah"), ("solo", "Jawa Tengah"), ("surakarta", "Jawa Tengah"),
    ("batam", "Kepulauan Riau"), ("medan", "Sumatera Utara"), ("makassar", "Sulawesi Selatan"),
    ("balikpapan", "Kalimantan Timur"), ("samarinda", "Kalimantan Timur"), ("pekanbaru", "Riau"),
    ("palembang", "Sumatera Selatan"), ("manado", "Sulawesi Utara"), ("pontianak", "Kalimantan Barat"),
    ("banjarmasin", "Kalimantan Selatan"), ("lombok", "Nusa Tenggara Barat"), ("mataram", "Nusa Tenggara Barat"),
    ("sumbawa", "Nusa Tenggara Barat"), ("lampung", "Lampung"), ("padang", "Sumatera Barat"),
]


def to_province(loc):
    s = str(loc).lower()
    for p in PROVINCES:  # nama provinsi eksplisit (terpanjang dulu agar 'Papua Barat' > 'Papua')
        pass
    for p in sorted(PROVINCES, key=len, reverse=True):
        if re.search(r"\b" + re.escape(p.lower()) + r"\b", s):
            return p
    for kw, prov in KEYWORDS:
        if kw in s:
            return prov
    return None


def main():
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tableau_exports")
    df = pd.read_csv(os.path.join(base, "vw_prediction_summary.csv"))
    df["province"] = df["location"].map(to_province)
    ok = df["province"].notna()
    print(f"Terpetakan: {ok.sum()}/{len(df)} ({ok.mean():.0%})")
    out = (df[ok].groupby(["province", "predicted_category"]).size()
           .reset_index(name="total_jobs"))
    out["country"] = "Indonesia"
    out.to_csv(os.path.join(base, "job_province_distribution.csv"), index=False, encoding="utf-8-sig")
    print(out.groupby("province").total_jobs.sum().sort_values(ascending=False).head(10).to_string())
    print("Tak terpetakan (contoh):", df[~ok]["location"].value_counts().head(8).to_dict())


if __name__ == "__main__":
    main()
