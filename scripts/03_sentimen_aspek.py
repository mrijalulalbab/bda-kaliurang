"""
03_sentimen_aspek.py
Final Project BDA - Kaliurang

Analisis ulasan Google Maps 6 objek wisata kawasan Kaliurang dengan PySpark.

  1. Pembersihan + label dari rating:
       3 kelas : negatif (1-2), netral (3), positif (4-5)
       2 kelas : kritis (1-3) vs positif (4-5)   <- dipakai untuk kesimpulan, karena kelas negatif & netral sangat kecil
  2. Klasifikasi sentimen: CountVectorizer + IDF + regresi logistik berbobot kelas.
     Evaluasi dengan validasi silang 5-fold (prediksi out-of-fold untuk SEMUA ulasan bertulis),
     dibandingkan baseline "selalu tebak kelas mayoritas".
  3. Kata paling berpengaruh: koefisien model biner (kata yang mendorong ke 'kritis').
  4. Keluhan per aspek: kamus kata kunci (regex) pada ulasan kritis, dibandingkan dengan tingkat
     penyebutan di ulasan positif (lift).

Input : data_raw/ulasan_gmaps.csv  (ekspor Apify compass/google-maps-reviews-scraper, diambil 16 Des 2026)
Output: data_clean/ulasan_bersih.csv, sentimen_metrik.csv, sentimen_confusion.csv, sentimen_per_objek.csv,
        kata_pengaruh_kritis.csv, aspek_keluhan.csv, aspek_keluhan_per_objek.csv, contoh_keluhan.csv
"""
import os
import pandas as pd
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, CountVectorizer, IDF, Normalizer
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.functions import vector_to_array
from pyspark.ml.evaluation import BinaryClassificationEvaluator

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, OUT = f"{BASE}/data_raw", f"{BASE}/data_clean"
spark = (SparkSession.builder.master("local[2]").appName("sentimen_kaliurang")
         .config("spark.sql.shuffle.partitions", "4").config("spark.ui.enabled", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

NAMA = {"Kaliurang Park - Botanical Garden": "Taman Wisata Kaliurang",
        "Lava Tour Merapi by Amtra Journey": "Lava Tour / Kaliadem",
        "Museum Gunungapi Merapi": "Museum Gunungapi Merapi",
        "Taman Gardu Pandang Kaliurang": "Gardu Pandang",
        "Tlogo Putri Kaliurang": "Tlogo Putri",
        "Ullen Sentalu Museum": "Ullen Sentalu"}

# ---------------- 1. muat & bersihkan ----------------
pdf = pd.read_csv(f"{RAW}/ulasan_gmaps.csv", usecols=["reviewId", "title", "stars", "text", "publishedAtDate"])
pdf = pdf.drop_duplicates("reviewId")
pdf["objek"] = pdf["title"].map(NAMA)
pdf["tanggal"] = (pd.to_datetime(pdf["publishedAtDate"], utc=True)
                  .dt.tz_convert("Asia/Jakarta").dt.strftime("%Y-%m-%d"))
pdf["teks"] = pdf["text"].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
pdf["ada_teks"] = pdf["teks"].ne("").astype(int)
pdf["stars"] = pdf["stars"].astype(int)
pdf["sentimen"] = pdf["stars"].map(lambda s: "negatif" if s <= 2 else ("netral" if s == 3 else "positif"))
pdf["kritis"] = (pdf["stars"] <= 3).astype(int)
kol = ["reviewId", "objek", "tanggal", "stars", "sentimen", "kritis", "ada_teks", "teks"]
pdf[kol].to_csv(f"{OUT}/ulasan_bersih.csv", index=False)

df = spark.createDataFrame(pdf[kol]).withColumn("tanggal", F.to_date("tanggal"))

# ---------------- 2. klasifikasi sentimen (5-fold CV) ----------------
STOP = ["yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "ada", "pada", "juga", "atau",
        "saya", "kami", "kita", "aku", "nya", "sih", "ya", "yg", "dg", "sy", "karena", "dll", "the", "and",
        "to", "of", "is", "in", "it", "for", "a", "an", "we", "i", "this", "that", "was", "are", "you"]

tk = (df.filter("ada_teks = 1")
        .withColumn("bersih", F.regexp_replace(F.lower("teks"), r"[^a-z\s]", " "))
        .withColumn("fold", F.abs(F.hash("reviewId")) % 5))
LABEL3 = {"negatif": 0.0, "netral": 1.0, "positif": 2.0}
tk = tk.withColumn("label3", F.create_map([F.lit(x) for kv in LABEL3.items() for x in kv])[F.col("sentimen")])
tk = tk.withColumn("label2", F.col("kritis").cast("double")).cache()


# regParam dipilih lewat validasi silang 5-fold (dicoba 0.05, 0.01, 0.003, 0.001; PR-AUC & F1 kritis terbaik di 0.01)
REG = float(os.environ.get("REG", "0.01"))


def pipa(label):
    return Pipeline(stages=[
        RegexTokenizer(inputCol="bersih", outputCol="tok", pattern="\\s+", minTokenLength=3),
        StopWordsRemover(inputCol="tok", outputCol="tok2", stopWords=STOP),
        CountVectorizer(inputCol="tok2", outputCol="tf", vocabSize=3000, minDF=2),
        IDF(inputCol="tf", outputCol="tfidf"),
        Normalizer(inputCol="tfidf", outputCol="fitur", p=2.0),          # panjang ulasan tidak mendominasi
        LogisticRegression(featuresCol="fitur", labelCol=label, weightCol="bobot", standardization=False,
                           regParam=REG, elasticNetParam=0.0, maxIter=300),
    ])


def beri_bobot(d, label):
    # bobot kelas seimbang: n / (k * n_kelas)
    cnt = {r[label]: r["count"] for r in d.groupBy(label).count().collect()}
    n, k = sum(cnt.values()), len(cnt)
    w = {c: n / (k * v) for c, v in cnt.items()}
    return d.withColumn("bobot", F.create_map([F.lit(x) for kv in w.items() for x in kv])[F.col(label)])


def cv(label):
    hasil = None
    for f in range(5):
        latih = beri_bobot(tk.filter(F.col("fold") != f), label)
        uji = tk.filter(F.col("fold") == f)
        p = (pipa(label).fit(latih).transform(uji)
               .withColumn("p_kritis", vector_to_array("probability")[1])
               .select("reviewId", "objek", F.col(label).alias("y"), F.col("prediction").alias("yhat"), "p_kritis"))
        hasil = p if hasil is None else hasil.unionByName(p)
    return hasil.toPandas()


def metrik(p, nama_kelas, model):
    rows = [{"model": model, "metrik": "akurasi", "nilai": (p.y == p.yhat).mean()}]
    mayor = p.y.value_counts().idxmax()
    rows.append({"model": model, "metrik": "akurasi_baseline_mayoritas", "nilai": (p.y == mayor).mean()})
    f1s = []
    for c, nm in nama_kelas.items():
        tp = ((p.y == c) & (p.yhat == c)).sum(); np_ = (p.yhat == c).sum(); nr = (p.y == c).sum()
        pr = tp / np_ if np_ else 0.0; rc = tp / nr if nr else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        f1s.append(f1)
        rows += [{"model": model, "metrik": f"presisi_{nm}", "nilai": pr},
                 {"model": model, "metrik": f"recall_{nm}", "nilai": rc},
                 {"model": model, "metrik": f"f1_{nm}", "nilai": f1},
                 {"model": model, "metrik": f"n_{nm}", "nilai": nr}]
    rows.append({"model": model, "metrik": "f1_makro", "nilai": sum(f1s) / len(f1s)})
    return rows


p3 = cv("label3")
p2 = cv("label2")
K3 = {0.0: "negatif", 1.0: "netral", 2.0: "positif"}
K2 = {1.0: "kritis", 0.0: "positif"}
# metrik ambang-bebas untuk model biner (dihitung Spark pada prediksi out-of-fold)
oof = spark.createDataFrame(p2[["y", "p_kritis"]])
auc = {mn: BinaryClassificationEvaluator(labelCol="y", rawPredictionCol="p_kritis", metricName=mn).evaluate(oof)
       for mn in ["areaUnderROC", "areaUnderPR"]}
extra = [{"model": "2_kelas", "metrik": "roc_auc", "nilai": auc["areaUnderROC"]},
         {"model": "2_kelas", "metrik": "pr_auc", "nilai": auc["areaUnderPR"]},
         {"model": "2_kelas", "metrik": "pr_auc_baseline_acak", "nilai": p2.y.mean()}]
met = pd.DataFrame(metrik(p3, K3, "3_kelas") + metrik(p2, K2, "2_kelas") + extra)
met["nilai"] = met["nilai"].astype(float).round(4)
met.to_csv(f"{OUT}/sentimen_metrik.csv", index=False)

conf = pd.concat([
    pd.crosstab(p3.y.map(K3), p3.yhat.map(K3)).stack().rename("n").reset_index().assign(model="3_kelas"),
    pd.crosstab(p2.y.map(K2), p2.yhat.map(K2)).stack().rename("n").reset_index().assign(model="2_kelas")])
conf.columns = ["aktual", "prediksi", "n", "model"]
conf.to_csv(f"{OUT}/sentimen_confusion.csv", index=False)

# ---------------- 3. kata paling berpengaruh (model biner, dilatih pada semua data) ----------------
m2 = pipa("label2").fit(beri_bobot(tk, "label2"))
vocab = m2.stages[2].vocabulary
coef = m2.stages[-1].coefficients.toArray()
kata = pd.DataFrame({"kata": vocab, "koefisien": coef})
pd.concat([kata.nlargest(25, "koefisien").assign(arah="mendorong_kritis"),
           kata.nsmallest(25, "koefisien").assign(arah="mendorong_positif")]).round(4) \
  .to_csv(f"{OUT}/kata_pengaruh_kritis.csv", index=False)

# ---------------- ringkasan per objek ----------------
po = (df.groupBy("objek").agg(
        F.count("*").alias("n_ulasan"), F.sum("ada_teks").alias("n_berteks"),
        F.round(F.avg("stars"), 2).alias("rating_rata2"),
        F.round(F.avg((F.col("stars") <= 3).cast("int")) * 100, 1).alias("pct_kritis_1_3"),
        F.round(F.avg((F.col("stars") == 5).cast("int")) * 100, 1).alias("pct_bintang_5"),
        F.min("tanggal").alias("ulasan_terlama"), F.max("tanggal").alias("ulasan_terbaru"))
      .orderBy("objek").toPandas())
# rating 6 bulan terakhir yang sama untuk semua objek (26 Jun - 15 Des 2026) agar adil
po2 = (df.filter("tanggal >= '2026-06-26'").groupBy("objek")
         .agg(F.count("*").alias("n_jendela"), F.round(F.avg("stars"), 2).alias("rating_jendela"),
              F.round(F.avg((F.col("stars") <= 3).cast("int")) * 100, 1).alias("pct_kritis_jendela")).toPandas())
po.merge(po2, on="objek").to_csv(f"{OUT}/sentimen_per_objek.csv", index=False)

# ---------------- 4. aspek keluhan ----------------
# Regex Indonesia; kata pujian umum ("ramah", "bersih") sengaja TIDAK dipakai sendirian.
ASPEK = {
    "Harga & tiket":         r"mahal|harga|\btiket|tarif|biaya|pungli|overprice|retribusi|\bhtm\b|expensive|\bfee\b|\bprice|\bpay\b|tidak sebanding|ga sebanding",
    "Parkir":                r"parkir|parkiran|parking",
    "Keramaian, antre & macet": r"\bramai|\brame\b|penuh|antre|antri|antrian|macet|padat|desak|sesak|crowded|\bqueue",
    "Kebersihan & toilet":   r"kotor|\bbau\b|sampah|toilet|\bwc\b|kamar mandi|jorok|kurang bersih|tidak bersih|ga bersih|debu|\btrash|dirty",
    "Fasilitas & perawatan": r"rusak|terawat|dirawat|fasilitas|mushola|musholla|tempat duduk|perbaikan|renovasi|kumuh|usang|berkarat|lapuk|outdated|abandoned|\bleak|pemeliharaan|maintenance",
    "Pelayanan & staf":      r"pelayanan|petugas|pegawai|karyawan|\bstaf|\bstaff|pemandu|\bguide|judes|kasar|tidak ramah|kurang ramah|jutek|sombong|security|satpam|komunikatif",
    "Akses & jalan":         r"akses|tanjakan|curam|jalan(?:nya|an)? (?:rusak|sempit|licin|berlubang|menanjak)|petunjuk arah|susah dicari|nyasar",
    "Cuaca & kabut":         r"hujan|kabut|berkabut|gerimis|mendung|dingin|becek|\bcloud",
    "Atraksi tidak sesuai harapan": r"biasa saja|biasa aja|kurang menarik|kecewa|membosankan|zonk|tidak sesuai|ga sesuai|gak sesuai|nggak sesuai|tidak worth|ga worth|gak worth|ekspektasi|ekspetasi|overrated|disappoint|kurang lengkap",
    "Aturan & jam buka":     r"\bjam\b|jam buka|\btutup|jadwal|aturan|dilarang|tidak boleh|gak boleh|ga boleh|gaboleh|foto|kamera|\bumur|\bclosed?\b|\bphoto",
}
txt = pdf[pdf.ada_teks == 1].copy()
txt["low"] = txt["teks"].str.lower()
txt["kelompok"] = (txt.stars <= 3).map({True: "kritis", False: "positif"})
kritis, positif = txt[txt.kelompok == "kritis"], txt[txt.kelompok == "positif"]
res = []
for a, pat in ASPEK.items():
    mk, mp = kritis.low.str.contains(pat, regex=True), positif.low.str.contains(pat, regex=True)
    res.append({"aspek": a, "n_kritis": int(mk.sum()), "pct_kritis": round(100 * mk.mean(), 1),
                "n_positif": int(mp.sum()), "pct_positif": round(100 * mp.mean(), 1),
                "lift": round(mk.mean() / mp.mean(), 2) if mp.mean() > 0 else None,
                "rating_rata2_penyebut": round(txt[txt.low.str.contains(pat, regex=True)].stars.mean(), 2)})
asp = pd.DataFrame(res).sort_values("n_kritis", ascending=False)
asp["n_total_kritis"], asp["n_total_positif"] = len(kritis), len(positif)
asp.to_csv(f"{OUT}/aspek_keluhan.csv", index=False)

rows_o = []
for o, g in kritis.groupby("objek"):
    for a, pat in ASPEK.items():
        rows_o.append({"objek": o, "aspek": a, "n": int(g.low.str.contains(pat, regex=True).sum()),
                       "n_kritis_objek": len(g)})
pd.DataFrame(rows_o).to_csv(f"{OUT}/aspek_keluhan_per_objek.csv", index=False)

# contoh keluhan (dipotong 200 karakter) + aspek yang terdeteksi, untuk laporan & validasi manual
ct = kritis[["objek", "tanggal", "stars", "teks", "low"]].copy()
ct["aspek_terdeteksi"] = ct.low.apply(lambda s: "; ".join(a for a, p in ASPEK.items()
                                                           if pd.Series([s]).str.contains(p, regex=True)[0]))
ct["teks"] = ct["teks"].str.slice(0, 200)
ct.drop(columns="low").sort_values(["objek", "stars", "tanggal"]).to_csv(f"{OUT}/contoh_keluhan.csv", index=False)

print(met.to_string(index=False))
print(asp.to_string(index=False))
spark.stop()
