"""
02_regresi_kunjungan.py
Final Project BDA - Kaliurang

Regresi linear (PySpark MLlib) kunjungan bulanan per objek wisata kawasan Kaliurang/Pakem
terhadap fitur kalender & cuaca, lalu forecast bulanan 2027.

Data:
  data_raw/kunjungan_bulanan_pakem_2025_2026q1.csv  (Dispar Sleman via Satu Data Sleman, 13 objek)
  data_clean/fitur_bulanan  (output script 01)

Model:  log(1 + kunjungan) = efek_objek + b1*hari_long_weekend(di luar Lebaran) + b2*hari_pasca_lebaran(H0..H+7)
                             + b3*hari_ramadan + b4*hari_libur_sekolah_reguler
  - efek objek (fixed effect) menangkap perbedaan ukuran tiap objek
  - fitur kalender menggantikan dummy bulan karena data baru 15 bulan

Validasi: latih Jan-Des 2025, uji Jan-Mar 2026 (out-of-sample; termasuk Ramadan & Lebaran 2026).
Lalu model dilatih ulang dengan seluruh data untuk forecast 2027.

Output: data_clean/forecast_2027_per_objek.csv, data_clean/forecast_2027_kawasan.csv,
        data_clean/koefisien_regresi.csv, data_clean/validasi_2026q1.csv
"""
import os, math
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, CLEAN = os.path.join(BASE, "data_raw"), os.path.join(BASE, "data_clean")

spark = SparkSession.builder.appName("BDA_Kaliurang_02_regresi").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

# Hujan sengaja TIDAK dimasukkan: dengan 15 bulan data, bulan hujan (Des-Jan) berimpit dengan libur
# akhir tahun sehingga koefisiennya palsu (positif). Efek hujan dianalisis di level harian (script 04).
FITUR = ["n_hari_long_weekend_non_lebaran", "n_hari_pasca_lebaran", "n_hari_ramadan", "libur_sekolah_reguler"]

fitur = (spark.read.parquet(os.path.join(CLEAN, "fitur_bulanan"))
         .withColumn("libur_sekolah_reguler",
                     F.greatest(F.lit(0), F.col("n_libur_sekolah_approx") - F.col("n_hari_jendela_lebaran")))
         .select("tahun", "bulan", "periode", *FITUR))

kunj = spark.read.csv(os.path.join(RAW, "kunjungan_bulanan_pakem_2025_2026q1.csv"), header=True, inferSchema=True)
data = (kunj.join(fitur, ["tahun", "bulan"])
        .withColumn("y", F.log1p("kunjungan")))

objek_idx = StringIndexer(inputCol="objek", outputCol="objek_idx")
objek_ohe = OneHotEncoder(inputCols=["objek_idx"], outputCols=["objek_vec"], dropLast=False)
assembler = VectorAssembler(inputCols=["objek_vec"] + FITUR, outputCol="features")
# fitIntercept=False karena one-hot objek tanpa dropLast sudah berperan sebagai intercept per objek;
# regularisasi ridge kecil untuk menstabilkan koefisien (data masih sedikit)
lr = LinearRegression(featuresCol="features", labelCol="y", fitIntercept=False,
                      regParam=0.01, elasticNetParam=0.0)
pipe = Pipeline(stages=[objek_idx, objek_ohe, assembler, lr])


def mape(df):
    r = (df.withColumn("ape", F.abs(F.col("pred") - F.col("kunjungan")) / F.col("kunjungan"))
         .agg(F.avg("ape")).first()[0])
    return r


# ---------- 1. Validasi out-of-sample ----------
train = data.filter("tahun = 2025")
test = data.filter("tahun = 2026")
m_val = pipe.fit(train)
sm_val = m_val.transform(train).agg(F.avg(F.exp(F.col("y") - F.col("prediction")))).first()[0]
pred_test = (m_val.transform(test).withColumn("pred", F.exp("prediction") * F.lit(sm_val) - 1))
val_objek = (pred_test.select("objek", "bulan", "kunjungan", F.round("pred").alias("pred"))
             .orderBy("objek", "bulan"))
val_total = (pred_test.groupBy("bulan").agg(F.sum("kunjungan").alias("aktual"),
                                            F.round(F.sum("pred")).alias("prediksi")).orderBy("bulan"))
print("\n=== Validasi Jan-Mar 2026 (model dilatih hanya dengan 2025) ===")
val_total.withColumn("error_%", F.round((F.col("prediksi") - F.col("aktual")) / F.col("aktual") * 100, 1)).show()
print("MAPE per objek-bulan: %.1f%%" % (100 * mape(pred_test.filter("kunjungan > 100"))))

# ---------- 2. Model final (semua data) ----------
m = pipe.fit(data)
lrm = m.stages[-1]
summ = lrm.summary
# Koreksi bias retransformasi log -> skala asli (Duan smearing estimator)
SMEAR = m.transform(data).agg(F.avg(F.exp(F.col("y") - F.col("prediction")))).first()[0]
print("Faktor smearing Duan: %.3f" % SMEAR)
print("\n=== Model final: R2 = %.3f, RMSE (log) = %.3f, n = %d ===" % (summ.r2, summ.rootMeanSquaredError, data.count()))
coef = lrm.coefficients.toArray()[-len(FITUR):]
rows = [(f, float(c), round((math.exp(c) - 1) * 100, 2)) for f, c in zip(FITUR, coef)]
koef = spark.createDataFrame(rows, ["fitur", "koefisien_log", "efek_per_hari_%"])
print("Efek tiap tambahan 1 hari dalam sebulan terhadap kunjungan:")
koef.show(truncate=False)

# ---------- 3. Forecast 2027 ----------
objek_list = data.select("objek", "kelompok").distinct()
f27 = fitur.filter("tahun = 2027").crossJoin(objek_list)
fc = (m.transform(f27).withColumn("forecast", F.round(F.exp("prediction") * F.lit(SMEAR) - 1))
      .select("tahun", "bulan", "objek", "kelompok", "forecast", *FITUR).orderBy("objek", "bulan"))
kawasan = (fc.groupBy("tahun", "bulan").agg(F.sum("forecast").alias("forecast_kawasan"))
           .join(fitur.filter("tahun = 2027").select("bulan", *FITUR), "bulan").orderBy("bulan"))
avg = kawasan.agg(F.avg("forecast_kawasan")).first()[0]
kawasan = (kawasan.withColumn("indeks_vs_rata2", F.round(F.col("forecast_kawasan") / F.lit(avg), 2))
           .withColumn("status", F.when(F.col("indeks_vs_rata2") >= 1.2, "PUNCAK - tambah kapasitas")
                       .when(F.col("indeks_vs_rata2") >= 1.0, "ramai")
                       .when(F.col("indeks_vs_rata2") >= 0.7, "normal").otherwise("sepi")))
print("\n=== Forecast kunjungan kawasan Kaliurang/Pakem 2027 (13 objek) ===")
kawasan.select("bulan", "forecast_kawasan", "indeks_vs_rata2", "status").show()

# ---------- 3b. Kalender hari padat 2027 ----------
# Prioritas mengikuti urutan besar koefisien per hari: pasca Lebaran > long weekend > libur sekolah
HARI = {1: "Minggu", 2: "Senin", 3: "Selasa", 4: "Rabu", 5: "Kamis", 6: "Jumat", 7: "Sabtu"}
nama_hari = F.create_map(*[x for k, v in HARI.items() for x in (F.lit(k), F.lit(v))])
hari = (spark.read.parquet(os.path.join(CLEAN, "fitur_harian")).filter("tahun = 2027")
        .withColumn("pasca", F.coalesce(F.col("hari_ke_lebaran").between(0, 7), F.lit(False)))
        .withColumn("sek_reg", (F.col("is_libur_sekolah_approx") == 1) & (F.col("is_jendela_lebaran") == 0))
        .withColumn("prioritas", F.when(F.col("pasca"), "1 - pasca Lebaran")
                    .when(F.col("is_long_weekend") == 1, "2 - long weekend")
                    .when(F.col("sek_reg") & (F.col("is_weekend") == 1), "3 - akhir pekan libur sekolah")
                    .when(F.col("sek_reg"), "4 - hari kerja libur sekolah")))
padat = (hari.filter(F.col("prioritas").isNotNull())
         .select("tanggal", nama_hari[F.col("dow")].alias("hari"), "nama_libur", "panjang_libur", "prioritas")
         .orderBy("tanggal"))
print("Hari prioritas di 2027:")
padat.groupBy("prioritas").count().orderBy("prioritas").show(truncate=False)

# ---------- 4. Simpan ----------
for name, d in [("forecast_2027_per_objek", fc), ("forecast_2027_kawasan", kawasan),
                ("koefisien_regresi", koef), ("validasi_2026q1", val_objek),
                ("kalender_hari_padat_2027", padat)]:
    d.toPandas().to_csv(os.path.join(CLEAN, name + ".csv"), index=False)
spark.stop()
