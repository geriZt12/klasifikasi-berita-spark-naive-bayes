# Naive Bayes Detik â€” Proyek Akhir Big Data, Kelompok 4
# Klasifikasi judul berita Indonesia dengan Spark MLlib.
#
# Input default: detik_news_cleaned.jsonl di HDFS.
# Kolom yang dipakai: id, date, category, title_clean.
# title_clean sudah lowercase dan tanda baca sudah dibersihkan pada tahap
# preprocessing kelompok. Script ini fokus pada tahap machine learning:
# tokenisasi -> stopword Bahasa Indonesia -> TF-IDF unigram+bigram ->
# Multinomial Naive Bayes -> evaluasi 80:20.
#
# Patokan metode: Putri Salsa Nabila (2026), "Klasifikasi Kategori Berita
# Menggunakan Algoritma Naive Bayes pada Dataset Berita Online",
# DOI 10.69693/ijmst.v4i3.14049. Jurnal patokan memakai AG News
# (Title+Description, 4 kategori, TF-IDF unigram+bigram, split 80:20,
# akurasi 87,96%). Proyek ini berbeda: data Detik hanya judul, Bahasa
# Indonesia, 9 kategori, dan pipeline wajib berjalan di HDFS + Spark MLlib.
#
# Cara pakai setelah JSONL di-upload ke HDFS:
#   spark-submit --master spark://spark-master:7077 naive_bayes_detik_mllib.py
# Opsi path lain:
#   spark-submit --master spark://spark-master:7077 naive_bayes_detik_mllib.py \
#     --input hdfs://namenode:8020/proyek_akhir_berita/detik_news_cleaned.jsonl \
#     --output hdfs://namenode:8020/proyek_akhir_berita/prediksi_detik_nb \
#     --model-output hdfs://namenode:8020/proyek_akhir_berita/model_detik_nb

import argparse

from pyspark.ml import Pipeline
from pyspark.ml.classification import NaiveBayes
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import (
    HashingTF,
    IDF,
    IndexToString,
    NGram,
    StopWordsRemover,
    StringIndexer,
    Tokenizer,
    VectorAssembler,
)
from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import ceil, col, count, countDistinct, length, rand, row_number, trim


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
    parser = argparse.ArgumentParser(description="Naive Bayes judul berita Detik dengan Spark MLlib")
    parser.add_argument(
        "--input",
        default="hdfs://namenode:8020/proyek_akhir_berita/detik_news_cleaned.jsonl",
        help="Path JSONL hasil preprocessing di HDFS",
    )
    parser.add_argument(
        "--output",
        default="hdfs://namenode:8020/proyek_akhir_berita/prediksi_detik_nb",
        help="Folder output prediksi CSV di HDFS",
    )
    parser.add_argument(
        "--model-output",
        default="hdfs://namenode:8020/proyek_akhir_berita/model_detik_nb",
        help="Folder output model Pipeline di HDFS",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    return parser.parse_args()


def main():
    args = parse_args()
    spark = SparkSession.builder.appName("DetikNews-NaiveBayesMLlib").getOrCreate()

    raw = spark.read.json(args.input)
    print("=== Jumlah baris input ===")
    print("input:", raw.count())

    data = (
        raw.select("id", "date", "category", "title_clean")
        .filter(col("category").isNotNull())
        .filter(col("title_clean").isNotNull())
        .filter(length(trim(col("title_clean"))) > 0)
    )

    # Judul yang sama tetapi kategorinya berbeda adalah label konflik.
    # Judul seperti ini dikeluarkan agar satu teks tidak dilatih dengan
    # dua jawaban berbeda.
    konflik = (
        data.groupBy("title_clean")
        .agg(countDistinct("category").alias("jumlah_kategori"))
        .filter(col("jumlah_kategori") > 1)
        .select("title_clean")
    )
    data = data.join(konflik, on="title_clean", how="left_anti")
    data = data.dropDuplicates(["title_clean", "category"]).cache()

    print("=== Setelah filter konflik label dan duplikat persis ===")
    print("data siap ML:", data.count())
    print("=== Distribusi kategori ===")
    data.groupBy("category").agg(count("*").alias("jumlah")).orderBy("category").show(20, truncate=False)

    labels = sorted(row["category"] for row in data.select("category").distinct().collect())
    print("Label urut alfabet:", labels)

    # Split stratified 80:20. Urutan acak dibuat di dalam setiap kategori,
    # lalu 20% pertama dari setiap kategori menjadi data uji.
    jendela = Window.partitionBy("category").orderBy(rand(args.seed))
    jendela_jumlah = Window.partitionBy("category")
    data_split = (
        data.withColumn("urutan", row_number().over(jendela))
        .withColumn("jumlah_kategori", count("*").over(jendela_jumlah))
        .withColumn("batas_test", ceil(col("jumlah_kategori") * args.test_ratio))
    )
    test = data_split.filter(col("urutan") <= col("batas_test")).drop("urutan", "jumlah_kategori", "batas_test").cache()
    train = data_split.filter(col("urutan") > col("batas_test")).drop("urutan", "jumlah_kategori", "batas_test").cache()

    print("=== Split stratified 80:20 ===")
    print("train:", train.count())
    print("test :", test.count())
    train.groupBy("category").agg(count("*").alias("train")).orderBy("category").show(20, truncate=False)
    test.groupBy("category").agg(count("*").alias("test")).orderBy("category").show(20, truncate=False)

    tokenizer = Tokenizer(inputCol="title_clean", outputCol="tokens")
    stopwords = StopWordsRemover(
        inputCol="tokens",
        outputCol="tokens_bersih",
        stopWords=STOPWORDS_ID,
    )
    bigram = NGram(n=2, inputCol="tokens_bersih", outputCol="bigrams")
    hashing_unigram = HashingTF(inputCol="tokens_bersih", outputCol="tf_unigram", numFeatures=20000)
    hashing_bigram = HashingTF(inputCol="bigrams", outputCol="tf_bigram", numFeatures=20000)
    assembler = VectorAssembler(inputCols=["tf_unigram", "tf_bigram"], outputCol="tf")
    idf = IDF(inputCol="tf", outputCol="features")
    label_indexer = StringIndexer(
        inputCol="category",
        outputCol="label",
        stringOrderType="alphabetAsc",
        handleInvalid="keep",
    )
    nb = NaiveBayes(featuresCol="features", labelCol="label", smoothing=1.0, modelType="multinomial")
    label_balik = IndexToString(inputCol="prediction", outputCol="prediksi", labels=labels)

    pipeline = Pipeline(
        stages=[
            tokenizer,
            stopwords,
            bigram,
            hashing_unigram,
            hashing_bigram,
            assembler,
            idf,
            label_indexer,
            nb,
            label_balik,
        ]
    )

    model = pipeline.fit(train)
    predictions = model.transform(test).cache()

    print("=== Contoh prediksi ===")
    predictions.select("id", "category", "prediksi", "title_clean").show(10, truncate=80)

    evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
    print("=== Evaluasi keseluruhan ===")
    for metric in ["accuracy", "weightedPrecision", "weightedRecall", "f1"]:
        nilai = evaluator.evaluate(predictions, {evaluator.metricName: metric})
        print(f"{metric}: {nilai:.4f}")

    print("=== Confusion matrix (baris=aktual, kolom=prediksi) ===")
    cm_df = (
        predictions.groupBy("category", "prediksi")
        .agg(count("*").alias("jumlah"))
        .orderBy("category", "prediksi")
    )
    cm_df.show(100, truncate=False)
    matriks = {(r["category"], r["prediksi"]): r["jumlah"] for r in cm_df.collect()}

    print("=== Classification report per kelas ===")
    print(f"{'label':<12} {'P':>7} {'R':>7} {'F1':>7} {'support':>8}")
    macro_p = macro_r = macro_f1 = 0.0
    for lab in labels:
        tp = matriks.get((lab, lab), 0)
        fp = sum(matriks.get((lain, lab), 0) for lain in labels if lain != lab)
        fn = sum(matriks.get((lab, lain), 0) for lain in labels if lain != lab)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        macro_p += precision
        macro_r += recall
        macro_f1 += f1
        print(f"{lab:<12} {precision:7.3f} {recall:7.3f} {f1:7.3f} {tp + fn:8d}")
    print(f"{'macro avg':<12} {macro_p/len(labels):7.3f} {macro_r/len(labels):7.3f} {macro_f1/len(labels):7.3f} {test.count():8d}")

    print("=== Kesalahan terbanyak ===")
    kesalahan = sorted(
        ((jumlah, aktual, prediksi) for (aktual, prediksi), jumlah in matriks.items() if aktual != prediksi),
        reverse=True,
    )
    for jumlah, aktual, prediksi in kesalahan[:15]:
        print(f"{jumlah:5d}  {aktual} -> {prediksi}")

    predictions.select("id", "date", "category", "prediksi", "title_clean").write.mode("overwrite").csv(
        args.output, header=True
    )
    model.write().overwrite().save(args.model_output)
    print("Prediksi tersimpan:", args.output)
    print("Model tersimpan:", args.model_output)

    spark.stop()


if __name__ == "__main__":
    main()


