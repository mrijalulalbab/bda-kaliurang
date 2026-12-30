"""Dashboard Kapasitas Layanan Wisata Kaliurang 2027.

Dipakai oleh notebook Colab dan oleh build_html.py. Semua angka dibaca dari berkas
hasil analisis PySpark (folder data_clean/), jadi angkanya sama dengan laporan.
"""
import os
import pandas as pd
import plotly.graph_objects as go

HIJAU, ORANYE, ABU, ABU_MUDA, TEKS = "#2F5D46", "#B4471F", "#9AA39C", "#D9DDD6", "#1E3329"
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
FONT = dict(family="Inter, Arial, sans-serif", size=13, color=TEKS)
CONFIG = dict(displayModeBar=False, responsive=True)

FILES = {
    "forecast": "data_clean/forecast_2027_kawasan.csv",
    "koef": "data_clean/koefisien_regresi.csv",
    "padat": "data_clean/kalender_hari_padat_2027.csv",
    "aspek": "data_clean/aspek_keluhan.csv",
    "aktual": "data_raw/kunjungan_bulanan_pakem_2025_2026q1.csv",
}


def muat(root="."):
    """Baca semua berkas yang dibutuhkan dashboard dari folder proyek."""
    return {k: pd.read_csv(os.path.join(root, v)) for k, v in FILES.items()}


def _fmt(n):
    return f"{n:,.0f}".replace(",", ".")


def _base(fig, tinggi=360, kiri=10, atas=34):
    fig.update_layout(font=FONT, height=tinggi, margin=dict(l=kiri, r=24, t=atas, b=10),
                      paper_bgcolor="white", plot_bgcolor="white", legend=dict(orientation="h", y=1.1, x=0))
    fig.update_xaxes(gridcolor="#EEF0EC", zeroline=False, title_font_size=12, automargin=True)
    fig.update_yaxes(gridcolor="#EEF0EC", zeroline=False, title_font_size=12, automargin=True)
    return fig


def ringkasan(D):
    f = D["forecast"]
    a = D["aktual"]
    a25 = a[a.tahun == 2025].kunjungan.sum()
    total = f.forecast_kawasan.sum()
    puncak = f.sort_values("forecast_kawasan", ascending=False).iloc[0]
    n_puncak = int(f.status.str.startswith("PUNCAK").sum())
    return dict(total=total, a25=a25, naik=(total / a25 - 1) * 100,
                bulan_puncak=BULAN[int(puncak.bulan) - 1], nilai_puncak=puncak.forecast_kawasan,
                n_puncak=n_puncak, n_padat=len(D["padat"]))


def fig_bulanan(D):
    f = D["forecast"].sort_values("bulan")
    a = D["aktual"]
    a25 = a[a.tahun == 2025].groupby("bulan").kunjungan.sum().reindex(range(1, 13))
    warna = [ORANYE if s.startswith("PUNCAK") else HIJAU for s in f.status]
    fig = go.Figure()
    fig.add_bar(x=BULAN, y=a25.values, name="Aktual 2025", marker_color=ABU_MUDA,
                hovertemplate="%{x} 2025: %{y:,.0f}<extra></extra>")
    fig.add_bar(x=BULAN, y=f.forecast_kawasan, name="Forecast 2027", marker_color=warna,
                hovertemplate="%{x} 2027: %{y:,.0f}<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_yaxes(title="kunjungan per bulan", tickformat=",.0f")
    return _base(fig, 380)


def fig_koef(D):
    k = D["koef"].copy()
    nama = {"n_hari_pasca_lebaran": "Pasca-Lebaran (H0 s.d. H+7)", "n_hari_long_weekend_non_lebaran": "Long weekend",
            "libur_sekolah_reguler": "Libur sekolah", "n_hari_ramadan": "Ramadan"}
    k["label"] = k.fitur.map(nama)
    k = k.sort_values("efek_per_hari_%")
    fig = go.Figure(go.Bar(x=k["efek_per_hari_%"], y=k.label, orientation="h",
                           marker_color=[ORANYE if v < 0 else HIJAU for v in k["efek_per_hari_%"]],
                           text=[f"{v:+.1f}%".replace(".", ",") for v in k["efek_per_hari_%"]], textposition="outside",
                           hovertemplate="%{y}: %{x:+.1f}% per hari<extra></extra>"))
    fig.update_xaxes(title="efek per tambahan satu hari", ticksuffix="%", range=[-12, 20])
    return _base(fig, 300, 170)



def fig_padat(D):
    p = D["padat"].copy()
    p["nama_libur"] = p.nama_libur.fillna("")
    kat = sorted(p.prioritas.unique())
    cols = ["tanggal", "hari", "nama_libur", "prioritas"]
    heads = ["Tanggal", "Hari", "Libur", "Prioritas"]

    def tabel(df, visible):
        return go.Table(visible=visible, columnwidth=[90, 70, 260, 150],
                        header=dict(values=heads, fill_color=TEKS, font=dict(color="white", size=13), align="left", height=30),
                        cells=dict(values=[df[c] for c in cols], align="left", height=26,
                                   fill_color=[["#F6F4EE" if i % 2 else "white" for i in range(len(df))]], font=dict(size=12)))
    fig = go.Figure([tabel(p, True)] + [tabel(p[p.prioritas == k], False) for k in kat])
    tombol = [dict(label=f"Semua ({len(p)})", method="update", args=[{"visible": [True] + [False] * len(kat)}])]
    for i, k in enumerate(kat):
        v = [False] * (len(kat) + 1)
        v[i + 1] = True
        tombol.append(dict(label=f"{k} ({(p.prioritas == k).sum()})", method="update", args=[{"visible": v}]))
    fig.update_layout(updatemenus=[dict(buttons=tombol, direction="down", x=0, y=1.14, xanchor="left", showactive=True)])
    return _base(fig, 520)




def fig_aspek(D):
    a = D["aspek"].sort_values("pct_kritis", ascending=False).head(5).sort_values("pct_kritis")
    fig = go.Figure()
    fig.add_bar(x=a.pct_kritis, y=a.aspek, orientation="h", name="Ulasan kritis (1-3 bintang)", marker_color=ORANYE,
                text=[f"{x:.1f}%".replace(".", ",") for x in a.pct_kritis], textposition="outside",
                hovertemplate="%{y}: %{x:.1f}% ulasan kritis<extra></extra>")
    fig.add_scatter(x=a.pct_positif, y=a.aspek, mode="markers", name="Ulasan positif (4-5 bintang)",
                    marker=dict(color=TEKS, size=9, symbol="diamond"), hovertemplate="%{y}: %{x:.1f}% ulasan positif<extra></extra>")
    fig.update_xaxes(title="% ulasan yang menyebut aspek", ticksuffix="%", range=[0, 36])
    fig = _base(fig, 330, 200, 70)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    return fig





# (id, judul, kesimpulan, fungsi, lebar kolom)
BAGIAN_A = [
    ("bulanan", "Forecast kunjungan per bulan 2027 dibanding aktual 2025", "Oranye = bulan puncak (Maret, Mei, Juli, Desember) yang perlu tambahan kapasitas.", fig_bulanan, "lebar"),
    ("koef", "Efek tiap faktor kalender", "Satu hari pasca-Lebaran menaikkan kunjungan paling besar. Ramadan menurunkannya.", fig_koef, "sempit"),
    ("padat", "Tanggal padat 2027", "78 tanggal perlu dijadwalkan. Saring per prioritas lewat menu di kiri atas tabel.", fig_padat, "penuh"),
]
BAGIAN_B = [
    ("aspek", "Aspek yang disebut di ulasan kritis", "Batang oranye = ulasan kritis, berlian = ulasan positif. Makin jauh batang dari berlian, makin khas keluhan.", fig_aspek, "penuh"),
]
