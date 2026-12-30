"""Buat Dashboard_Kaliurang.html (satu berkas, bisa dibuka offline).

Jalankan dari folder proyek:  python dashboard/build_html.py
"""
import os
import sys
import plotly.io as pio

sys.path.insert(0, os.path.dirname(__file__))
import dashboard as d

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
D = d.muat(ROOT)
R = d.ringkasan(D)
fmt = d._fmt

first = [True]


def kartu(judul, ket, fungsi, lebar):
    fig = fungsi(D)
    html = pio.to_html(fig, full_html=False, include_plotlyjs="inline" if first[0] else False,
                       config=d.CONFIG)
    first[0] = False
    return f'<section class="kartu {lebar}"><h3>{judul}</h3><p class="ket">{ket}</p>{html}</section>'


def bagian(daftar):
    return "".join(kartu(j, k, f, l) for _, j, k, f, l in daftar)


kpi = f"""
<div class="kpi">
 <div><span class="v">{fmt(R['total'])}</span><span class="l">perkiraan kunjungan 2027</span></div>
 <div><span class="v">+{R['naik']:.0f}%</span><span class="l">dibanding aktual 2025 ({fmt(R['a25'])})</span></div>
 <div class="oranye"><span class="v">{R['n_puncak']} bulan puncak</span><span class="l">Maret, Mei, Juli, Desember</span></div>
 <div class="oranye"><span class="v">{R['n_padat']} tanggal padat</span><span class="l">yang perlu dijadwalkan di 2027</span></div>
</div>"""

# plotly inline harus dimuat sebelum grafik pertama: bagian A memuat grafik pertama
isi_a = bagian(d.BAGIAN_A)
isi_b = bagian(d.BAGIAN_B)

html = f"""<!doctype html>
<html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kapasitas layanan wisata Kaliurang 2027</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#F6F4EE;color:#1E3329;font-family:Inter,Arial,sans-serif;line-height:1.5}}
header{{background:#1E3329;color:#F6F4EE;padding:36px 5vw 30px}} header small{{letter-spacing:.08em;color:#C9D1C6}}
h1{{margin:6px 0 4px;font-size:30px;font-weight:600;max-width:900px}} header p{{margin:0;color:#C9D1C6;max-width:760px}}
main{{padding:24px 5vw 40px;max-width:1280px;margin:auto}}
.kpi{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin:-52px 0 8px}}
.kpi div{{background:white;border-radius:10px;padding:16px 18px;box-shadow:0 1px 4px #0001;border-top:4px solid #2F5D46}}
.kpi .oranye{{border-top-color:#B4471F}} .kpi .v{{display:block;font-size:28px;font-weight:600}} .kpi .l{{font-size:13px;color:#4d5f55}}
h2{{margin:34px 0 4px;font-size:22px}} h2 span{{color:#B4471F}} .sub{{margin:0 0 14px;color:#4d5f55}}
.grid{{display:grid;grid-template-columns:repeat(12,1fr);gap:14px}}
.kartu{{background:white;border-radius:10px;padding:16px 18px;box-shadow:0 1px 4px #0001;min-width:0}}
.kartu.penuh{{grid-column:span 12}} .kartu.lebar{{grid-column:span 7}} .kartu.sempit{{grid-column:span 5}}
.kartu h3{{margin:0;font-size:16px}} .ket{{margin:2px 0 8px;font-size:13px;color:#4d5f55}}
.catatan{{background:white;border-left:4px solid #B4471F;border-radius:6px;padding:14px 18px;margin-top:30px;font-size:14px}}
.catatan ul{{margin:6px 0 0;padding-left:20px}} footer{{padding:20px 5vw 36px;color:#4d5f55;font-size:13px;max-width:1280px;margin:auto}}
@media(max-width:900px){{.kartu.lebar,.kartu.sempit,.kartu.penuh{{grid-column:span 12}} h1{{font-size:24px}}}}
</style></head><body>
<header><small>FINAL PROJECT BIG DATA ANALYTICS</small>
<h1>Kapan kawasan Kaliurang perlu tambahan kapasitas layanan di 2027?</h1>
<p>Untuk Dinas Pariwisata Sleman dan pengelola kawasan: kapan menambah petugas, parkir, dan shuttle, dan aspek layanan apa yang diperbaiki lebih dulu.</p></header>
<main>{kpi}
<h2><span>Bagian A</span> Kapan perlu tambahan kapasitas?</h2><p class="sub">Forecast kunjungan 2027 dari regresi linear PySpark dan kalender tanggal padat.</p>
<div class="grid">{isi_a}</div>
<h2><span>Bagian B</span> Apa yang dikeluhkan pengunjung?</h2><p class="sub">Analisis 2.500 ulasan Google Maps dengan TF-IDF dan regresi logistik.</p>
<div class="grid">{isi_b}</div>
<div class="catatan"><b>Batasan yang perlu diingat</b><ul>
<li>Data kunjungan per objek baru 15 bulan (Jan 2025 - Mar 2026), dengan satu Lebaran. Forecast tepat untuk <b>mengurutkan bulan</b>, belum untuk angka pasti: pada uji Jan-Mar 2026 selisihnya +22%, -15%, dan -51%.</li>
<li>Model ulasan kritis (ROC-AUC 0,865) menangkap sekitar 47% ulasan kritis, jadi hasil aspek dibaca sebagai urutan prioritas, bukan hitungan lengkap.</li>
</ul></div></main>
<footer>Muh. Rijalul Albab Ulinnur (24523196) &middot; Dwi Pramesti (24523046). Sumber: Dispar Sleman, API Hari Libur Indonesia, SKB libur 2027, Google Maps (Apify). Kode dan data: folder <code>scripts/</code> dan <code>data_clean/</code>.</footer>
</body></html>"""

out = os.path.join(ROOT, "dashboard", "Dashboard_Kaliurang.html")
open(out, "w", encoding="utf-8").write(html)
print("ok", out, round(len(html) / 1e6, 2), "MB")
