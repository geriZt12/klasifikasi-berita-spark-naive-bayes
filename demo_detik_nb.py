# Demo model Naive Bayes Detik yang sudah dilatih dengan Spark MLlib.
#
# Contoh pemakaian dari PowerShell setelah file ini disalin ke spark-master:
#   docker cp demo_detik_nb.py spark-master:/tmp/
#   docker exec -e HADOOP_USER_NAME=hadoop spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /tmp/demo_detik_nb.py "timnas indonesia menang melawan thailand"
#
# Tanpa argumen judul, script memakai tiga contoh judul bawaan.
# Mode interaktif untuk demo live:
#   docker exec -it -e HADOOP_USER_NAME=hadoop spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /tmp/demo_detik_nb.py --interaktif

import argparse
import re

from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession


MODEL_PATH = "hdfs://namenode:8020/proyek_akhir_berita/model_detik_nb"
CONTOH_JUDUL = [
    "timnas indonesia menang melawan thailand",
    "harga saham bank naik setelah laporan keuangan dirilis",
    "motor listrik baru bisa menempuh jarak seratus kilometer sekali cas",
]
LABELS = ["finance", "food", "health", "hot", "inet", "news", "oto", "sport", "travel"]


def bersihkan_judul(judul):
    judul = judul.lower()
    judul = re.sub(r"[^a-z0-9\s]", " ", judul)
    return re.sub(r"\s+", " ", judul).strip()


def parse_args():
    parser = argparse.ArgumentParser(description="Demo klasifikasi judul berita Detik")
    parser.add_argument("judul", nargs="*", help="Judul berita yang ingin diklasifikasikan")
    parser.add_argument("--model", default=MODEL_PATH, help="Path model Pipeline di HDFS")
    parser.add_argument("--interaktif", action="store_true", help="Minta judul berulang kali dari terminal")
    return parser.parse_args()


def tampilkan_prediksi(spark, model, daftar_judul):
    # Pipeline hasil training juga memuat StringIndexer untuk kolom category.
    # Nilai category dummy hanya memenuhi kebutuhan pipeline dan tidak dipakai
    # untuk menentukan prediksi; prediksi berasal dari title_clean.
    data = spark.createDataFrame(
        [(bersihkan_judul(judul), "news") for judul in daftar_judul],
        ["title_clean", "category"],
    )

    hasil = model.transform(data).select("title_clean", "prediksi", "probability").collect()
    for baris in hasil:
        probabilitas = list(baris["probability"])
        tiga_teratas = sorted(zip(LABELS, probabilitas), key=lambda item: item[1], reverse=True)[:3]

        print()
        print(f"Judul    : {baris['title_clean']}")
        print(f"Prediksi : {baris['prediksi']}")
        print("Tiga kategori teratas:")
        for label, nilai in tiga_teratas:
            batang = "#" * round(nilai * 30)
            print(f"  {label:<8} {nilai * 100:6.2f}% {batang}")


def main():
    args = parse_args()
    spark = SparkSession.builder.appName("DetikNews-DemoNaiveBayes").getOrCreate()
    model = PipelineModel.load(args.model)

    print("=== Demo klasifikasi judul berita Detik ===")
    if args.interaktif:
        print("Ketik judul berita lalu tekan Enter. Ketik 'keluar' untuk berhenti.")
        while True:
            judul = input("\nMasukkan judul: ").strip()
            if judul.lower() in {"", "keluar", "exit", "quit"}:
                break
            tampilkan_prediksi(spark, model, [judul])
    else:
        daftar_judul = [" ".join(args.judul)] if args.judul else CONTOH_JUDUL
        tampilkan_prediksi(spark, model, daftar_judul)

    spark.stop()


if __name__ == "__main__":
    main()
