# Final Project BDA: Kapasitas Layanan Wisata Kaliurang 2027

Muh. Rijalul Albab Ulinnur (24523196) · Dwi Pramesti (24523046)

**Pertanyaan bisnis:** kapan kawasan Kaliurang perlu tambahan kapasitas layanan (petugas, parkir, shuttle), dan aspek layanan apa yang diperbaiki lebih dulu?

**Dua model PySpark:**
1. Regresi linear: kunjungan bulanan + kalender libur, menghasilkan forecast 2027 dan 78 tanggal padat (jawaban "kapan").
2. Regresi logistik + TF-IDF: ulasan Google Maps, menghasilkan penanda ulasan kritis dan aspek keluhan (jawaban "apa").

## Isi folder
| Folder | Isi |
|---|---|
| `laporan/` | Laporan akhir (PDF, dan Word untuk diedit) |
| `dashboard/` | `Dashboard_Kaliurang.html` (buka di browser) dan `Dashboard_Kaliurang.ipynb` (Google Colab) |
| `scripts/` | Tiga skrip PySpark, dijalankan berurutan |
| `data_raw/` | Data mentah (5 sumber) |
| `data_clean/` | Hasil analisis |

## Menjalankan ulang
```
pip install -r requirements.txt
python scripts/01_fitur_kalender_cuaca.py
python scripts/02_regresi_kunjungan.py
python scripts/03_sentimen_aspek.py
python dashboard/build_html.py
```
Perlu Python 3.10+ dan Java 17+. Hasil ada di `data_clean/`.

## Catatan data

`data_raw/ulasan_gmaps.csv` hanya memuat kolom yang dipakai analisis (ID ulasan, nama objek, bintang, teks, tanggal). Data pribadi reviewer (nama, foto, profil) tidak disertakan.
