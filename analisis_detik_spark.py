# Analisis Spark Detik â€” Proyek Akhir Big Data, Kelompok 4
# Klasifikasi Berita Indonesia, Naive Bayes (Spark MLlib).
#
# Dataset: detik_news_cleaned.jsonl (90.850 judul Detik, 2020-01-01 s.d.
# 2020-06-13, 9 kategori). Kolom: id, date, year_month, category,
# title_raw, title_clean, char_len, word_count.
#
# Script ini mengisi syarat panduan "minimal 3 analisis Spark
# SQL/DataFrame" untuk data Detik. Script analisis lama
# (analisis_spark_minggu2.py) khusus SEACrowd dan TIDAK dipakai untuk
# data ini. Tahap machine learning ada di naive_bayes_detik_mllib.py.
#
# Cara pakai (di mesin lab yang sudah ada Hadoop + Spark, setelah upload):
#   hdfs dfs -mkdir -p /proyek_akhir_berita
#   hdfs dfs -put detik_news_cleaned.jsonl /proyek_akhir_berita/
#   spark-submit --master spark://spark-master:7077 analisis_detik_spark.py
#
# Tiap blok print "=== Analisis ... ===" di bawah adalah 1 screenshot
# untuk laporan/artikel. Angka ekspektasi di komentar dicek langsung
# dari file JSONL kelompok (audit 2026-12-07).

import argparse

from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import (
    avg, col, count, countDistinct, explode, length, row_number, split, trim,
    when, min as spark_min, max as spark_max,
)

# Stopword Bahasa Indonesia yang sama dengan script ML, supaya kata
# dominan di Analisis 4 konsisten dengan fitur yang dilatih model.
STOPWORDS_ID = [
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dengan",
    "adalah", "ini", "itu", "ada", "juga", "tidak", "akan", "atau",
    "sebagai", "oleh", "karena", "dalam", "lebih", "sudah", "saat",
    "setelah", "sebelum", "antara", "ketika", "jika", "kalau", "agar",
    "supaya", "namun", "tetapi", "sedangkan", "lalu", "kemudian", "bisa",
    "dapat", "harus", "telah", "sedang", "masih", "para", "seorang",
    "sebuah", "suatu", "ia", "dia", "mereka", "kami", "kita", "saya",
    "anda", "belum", "hanya", "saja", "pun", "lah", "kah", "tersebut",
    "yakni", "yaitu", "hingga", "sampai", "sejak", "tanpa", "bagi",
    "tentang", "terhadap", "melalui", "menjadi", "serta", "maupun",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Analisis Spark data Detik")
    parser.add_argument(
        "--input",
        default="hdfs://namenode:8020/proyek_akhir_berita/detik_news_cleaned.jsonl",
        help="Path JSONL hasil preprocessing di HDFS",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    spark = SparkSession.builder.appName("DetikNews-AnalisisSpark").getOrCreate()

    df = spark.read.json(args.input).cache()
    print("=== Skema ===")
    df.printSchema()
    total = df.count()
    print("=== Jumlah baris ===")
    print("total:", total)  # ekspektasi: 90850

    # --- Analisis 1: distribusi kategori + persentase ---
    # Ekspektasi (terverifikasi dari JSONL): news 32.326 (35,58%),
    # hot 16.295 (17,94%), finance 14.133 (15,56%), travel 6.454 (7,10%),
    # inet 5.622 (6,19%), health 4.897 (5,39%), oto 4.375 (4,82%),
    # food 4.314 (4,75%), sport 2.434 (2,68%).
    # news vs sport ~13x â€” tulis sebagai keterbatasan di artikel, dan
    # evaluasi ML harus lapor precision/recall/F1 per kelas.
    print("=== Analisis 1: distribusi kategori ===")
    distribusi = (
        df.groupBy("category")
        .agg(count("*").alias("jumlah"))
        .withColumn("persen", col("jumlah") / total * 100)
        .orderBy(col("jumlah").desc())
    )
    distribusi.show(20, truncate=False)

    # --- Analisis 2: kualitas data + panjang judul per kategori ---
    # Ekspektasi: judul kosong 0; duplikat persis judul+kategori 5 baris
    # ekstra; judul multi-kategori 3 judul (6 baris). Rata-rata kata per
    # kategori antara 8,15 (inet) dan 10,75 (food); median keseluruhan
    # 10 kata.
    print("=== Analisis 2a: kualitas data ===")
    df.select(
        count(when(col("title_clean").isNull() | (trim(col("title_clean")) == ""), 1)).alias("judul_kosong"),
        count(when(col("category").isNull(), 1)).alias("kategori_kosong"),
        count("*").alias("total"),
    ).show()
    unik = df.select("title_clean", "category").distinct().count()
    print("pasangan judul+kategori unik:", unik)
    print("duplikat persis:", total - unik)  # ekspektasi: 5
    konflik = (
        df.groupBy("title_clean")
        .agg(countDistinct("category").alias("jumlah_kategori"))
        .filter(col("jumlah_kategori") > 1)
        .count()
    )
    print("judul multi-kategori:", konflik)  # ekspektasi: 3

    print("=== Analisis 2b: panjang judul per kategori ===")
    (
        df.groupBy("category")
        .agg(
            avg("word_count").alias("rata_kata"),
            spark_min("word_count").alias("min_kata"),
            spark_max("word_count").alias("max_kata"),
            avg("char_len").alias("rata_karakter"),
        )
        .orderBy(col("rata_kata").desc())
        .show(20, truncate=False)
    )

    # --- Analisis 3: tren jumlah berita per bulan ---
    # Ekspektasi: 2020-01 16.279, 2020-02 16.150, 2020-03 18.093,
    # 2020-04 16.635, 2020-05 16.359, 2020-06 7.334.
    # Juni lebih kecil karena data hanya sampai 13 Juni 2020, bukan
    # karena beritanya turun â€” tulis catatan itu di artikel.
    print("=== Analisis 3: tren per bulan ===")
    tren = df.groupBy("year_month").agg(count("*").alias("jumlah")).orderBy("year_month")
    tren.show(20, truncate=False)
    print("=== Analisis 3b: per bulan per kategori ===")
    (
        df.groupBy("year_month", "category")
        .agg(count("*").alias("jumlah"))
        .orderBy("year_month", col("jumlah").desc())
        .show(60, truncate=False)
    )

    # --- Analisis 4: kata dominan per kategori (top 10) ---
    # Ekspektasi contoh: news didominasi "corona", sport ada "motogp"
    # dan "olimpiade", inet ada "ponsel" dan "google". Kata "corona"
    # muncul besar di hampir semua kategori karena periode datanya
    # awal pandemi â€” itu bahan diskusi di artikel.
    print("=== Analisis 4: kata dominan per kategori ===")
    kata = (
        df.select("category", explode(split(col("title_clean"), r"\s+")).alias("kata"))
        .filter(length(col("kata")) > 2)
        .filter(~col("kata").isin(STOPWORDS_ID))
        .groupBy("category", "kata")
        .agg(count("*").alias("jumlah"))
    )
    jendela = Window.partitionBy("category").orderBy(col("jumlah").desc())
    (
        kata.withColumn("peringkat", row_number().over(jendela))
        .filter(col("peringkat") <= 10)
        .orderBy("category", "peringkat")
        .show(100, truncate=False)
    )

    # Simpan dua tabel ringkas ke HDFS sebagai bukti analisis.
    distribusi.write.mode("overwrite").csv(
        "hdfs://namenode:8020/proyek_akhir_berita/analisis_distribusi_kategori", header=True
    )
    tren.write.mode("overwrite").csv(
        "hdfs://namenode:8020/proyek_akhir_berita/analisis_tren_bulanan", header=True
    )
    print("Tersimpan: hdfs://namenode:8020/proyek_akhir_berita/analisis_distribusi_kategori")
    print("Tersimpan: hdfs://namenode:8020/proyek_akhir_berita/analisis_tren_bulanan")

    spark.stop()


if __name__ == "__main__":
    main()

