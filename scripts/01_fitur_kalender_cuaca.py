"""
01_fitur_kalender_cuaca.py
Final Project BDA - Kaliurang

Membangun tabel fitur harian & bulanan (2015-2027) dari:
  data_raw/cuaca_harian_kaliurang_2015_2026.csv  (Open-Meteo archive, -7.597, 110.425)
  data_raw/libur_nasional_2015_2027.csv           (libur nasional + cuti bersama 2027)

Output:
  data_clean/fitur_harian/   (parquet + csv)
  data_clean/fitur_bulanan/  (parquet + csv)

Cara jalan (dari folder project):
  python scripts/01_fitur_kalender_cuaca.py
"""
import os
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "data_raw")
CLEAN = os.path.join(BASE, "data_clean")

spark = (SparkSession.builder.appName("BDA_Kaliurang_01_fitur")
         .config("spark.sql.session.timeZone", "Asia/Jakarta")
         .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

# ---------- 1. Baca data mentah ----------
cuaca = (spark.read.csv(os.path.join(RAW, "cuaca_harian_kaliurang_2015_2026.csv"),
                        header=True, inferSchema=True)
         .withColumn("tanggal", F.to_date("tanggal")))

libur = (spark.read.csv(os.path.join(RAW, "libur_nasional_2015_2027.csv"),
                        header=True, inferSchema=True)
         .withColumn("tanggal", F.to_date("tanggal"))
         .groupBy("tanggal")
         .agg(F.concat_ws(" / ", F.collect_set("nama_libur")).alias("nama_libur"),
              F.max(F.when(F.col("jenis") == "cuti_bersama", 1).otherwise(0)).alias("is_cuti_bersama")))

# ---------- 2. Kalender lengkap 2015-01-01 s.d. 2027-12-31 ----------
kal = spark.sql("SELECT explode(sequence(to_date('2015-01-01'), to_date('2027-12-31'), "
                "interval 1 day)) AS tanggal")

df = (kal.join(libur, "tanggal", "left").join(cuaca, "tanggal", "left")
      .withColumn("tahun", F.year("tanggal"))
      .withColumn("bulan", F.month("tanggal"))
      .withColumn("dow", F.dayofweek("tanggal"))              # 1=Minggu ... 7=Sabtu
      .withColumn("is_weekend", F.col("dow").isin(1, 7).cast("int"))
      .withColumn("is_libur", F.col("nama_libur").isNotNull().cast("int"))
      .withColumn("is_cuti_bersama", F.coalesce("is_cuti_bersama", F.lit(0)))
      .withColumn("is_off", F.greatest("is_weekend", "is_libur")))

w = Window.orderBy("tanggal")
# Harpitnas: hari kerja yang diapit hari off di kiri dan kanan
df = df.withColumn("is_harpitnas",
                   ((F.col("is_off") == 0) & (F.lag("is_off", 1).over(w) == 1)
                    & (F.lead("is_off", 1).over(w) == 1)).cast("int"))

# Long weekend: rangkaian >= 3 hari off berturut-turut (harpitnas dihitung off)
df = df.withColumn("off2", F.greatest("is_off", F.coalesce("is_harpitnas", F.lit(0))))
df = df.withColumn("grp", F.sum(F.when(F.col("off2") == 0, 1).otherwise(0)).over(
    w.rowsBetween(Window.unboundedPreceding, 0)))
run = df.filter("off2 = 1").groupBy("grp").agg(F.count("*").alias("panjang_libur"))
df = (df.join(run, "grp", "left")
      .withColumn("panjang_libur", F.when(F.col("off2") == 1, F.col("panjang_libur")).otherwise(0))
      .withColumn("is_long_weekend", (F.col("panjang_libur") >= 3).cast("int")))

# Jendela Lebaran: H-7 s.d. H+7 dari hari pertama Idul Fitri
idul = (spark.read.csv(os.path.join(RAW, "libur_nasional_2015_2027.csv"), header=True)
        .filter(F.lower("nama_libur").rlike("idul fitri") & (F.col("jenis") == "libur_nasional"))
        .withColumn("tanggal", F.to_date("tanggal"))
        .groupBy(F.year("tanggal").alias("tahun")).agg(F.min("tanggal").alias("tgl_lebaran")))
df = (df.join(idul, "tahun", "left")
      .withColumn("hari_ke_lebaran", F.datediff("tanggal", "tgl_lebaran"))
      .withColumn("is_jendela_lebaran", F.col("hari_ke_lebaran").between(-7, 7).cast("int"))
      # Ramadan ~ 30 hari sebelum 1 Syawal (pendekatan, selisih 1 hari tidak berpengaruh di agregat bulanan)
      .withColumn("is_ramadan", F.col("hari_ke_lebaran").between(-30, -1).cast("int")))

# Libur sekolah DIY (PENDEKATAN - ganti dengan kalender pendidikan Disdikpora DIY bila sudah ada):
#   kenaikan kelas ~ 24 Jun - 14 Jul, semester ganjil ~ 20 Des - 3 Jan, + jendela Lebaran
md = F.date_format("tanggal", "MM-dd")
df = df.withColumn("is_libur_sekolah_approx",
                   ((md >= "06-24") & (md <= "07-14") | (md >= "12-20") | (md <= "01-03")
                    | (F.col("is_jendela_lebaran") == 1)).cast("int"))

# Cuaca
df = (df.withColumn("hari_hujan", F.when(F.col("curah_hujan_mm").isNull(), None)
                    .otherwise((F.col("curah_hujan_mm") >= 1).cast("int")))
        .withColumn("hujan_lebat", F.when(F.col("curah_hujan_mm").isNull(), None)
                    .otherwise((F.col("curah_hujan_mm") >= 20).cast("int"))))

harian = df.select("tanggal", "tahun", "bulan", "dow", "is_weekend", "is_libur", "is_cuti_bersama",
                   "nama_libur", "is_harpitnas", "panjang_libur", "is_long_weekend",
                   "hari_ke_lebaran", "is_jendela_lebaran", "is_ramadan", "is_libur_sekolah_approx",
                   "curah_hujan_mm", "hari_hujan", "hujan_lebat").orderBy("tanggal")

# ---------- 3. Agregat bulanan ----------
bulanan = (harian.groupBy("tahun", "bulan").agg(
    F.count("*").alias("n_hari"),
    F.sum("is_weekend").alias("n_weekend"),
    F.sum(F.when((F.col("is_libur") == 1) & (F.col("is_weekend") == 0), 1).otherwise(0)).alias("n_libur_hari_kerja"),
    F.sum("is_long_weekend").alias("n_hari_long_weekend"),
    F.max("is_jendela_lebaran").alias("ada_lebaran"),
    F.sum("is_jendela_lebaran").alias("n_hari_jendela_lebaran"),
    F.sum("is_ramadan").alias("n_hari_ramadan"),
    F.sum(F.col("hari_ke_lebaran").between(0, 7).cast("int")).alias("n_hari_pasca_lebaran"),
    F.sum(((F.col("is_long_weekend") == 1) & ~F.coalesce(F.col("hari_ke_lebaran").between(0, 7), F.lit(False)))
          .cast("int")).alias("n_hari_long_weekend_non_lebaran"),
    F.sum("is_libur_sekolah_approx").alias("n_libur_sekolah_approx"),
    F.sum("curah_hujan_mm").alias("total_hujan_mm"),
    F.sum("hari_hujan").alias("n_hari_hujan"),
    F.sum("hujan_lebat").alias("n_hujan_lebat"),
    F.count("curah_hujan_mm").alias("n_hari_data_cuaca")))

# Bulan tanpa data cuaca lengkap (Des 2026 sebagian, 2027) -> isi klimatologi rata-rata 2015-2025
klim = (bulanan.filter((F.col("tahun") <= 2025))
        .groupBy("bulan").agg(F.avg("total_hujan_mm").alias("klim_hujan_mm"),
                              F.avg("n_hari_hujan").alias("klim_hari_hujan")))
bulanan = (bulanan.join(klim, "bulan")
           .withColumn("cuaca_klimatologi", (F.col("n_hari_data_cuaca") < F.col("n_hari")).cast("int"))
           .withColumn("total_hujan_mm", F.when(F.col("cuaca_klimatologi") == 1, F.col("klim_hujan_mm"))
                       .otherwise(F.col("total_hujan_mm")))
           .withColumn("n_hari_hujan", F.when(F.col("cuaca_klimatologi") == 1, F.col("klim_hari_hujan"))
                       .otherwise(F.col("n_hari_hujan")))
           .drop("klim_hujan_mm", "klim_hari_hujan")
           .withColumn("periode", F.make_date("tahun", "bulan", F.lit(1)))
           .orderBy("tahun", "bulan"))

# ---------- 4. Simpan ----------
for name, d in [("fitur_harian", harian), ("fitur_bulanan", bulanan)]:
    d.write.mode("overwrite").parquet(os.path.join(CLEAN, name))
    d.toPandas().to_csv(os.path.join(CLEAN, name + ".csv"), index=False)
    print(f"{name}: {d.count()} baris")

bulanan.filter("tahun = 2027").select("periode", "n_weekend", "n_libur_hari_kerja",
                                     "n_hari_long_weekend", "ada_lebaran", "total_hujan_mm").show(12)
spark.stop()
