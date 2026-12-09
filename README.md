# Klasifikasi Berita Indonesia dengan Apache Spark dan Naive Bayes

Proyek akhir Big Data Kelompok 4 yang mengklasifikasikan judul berita Detik ke dalam sembilan kategori menggunakan HDFS, Apache Spark, dan Spark MLlib.

## Ringkasan

- Dataset: 90.850 judul berita Detik yang telah dibersihkan, periode 1 Januari–13 Juni 2020.
- Kategori: `finance`, `food`, `health`, `hot`, `inet`, `news`, `oto`, `sport`, dan `travel`.
- Data siap machine learning: 90.839 baris setelah duplikat persis dan judul dengan konflik label dibuang.
- Pembagian data: stratified split 80:20, terdiri atas 72.668 data train dan 18.171 data test.
- Model: Multinomial Naive Bayes dengan TF-IDF unigram dan bigram.

Dataset mentah tidak disertakan dalam repositori ini. Untuk menjalankan ulang pipeline, siapkan dataset JSONL dengan kolom teks `title_clean` dan kolom label `category`, lalu simpan dataset tersebut di HDFS.

## Pipeline

```text
Dataset JSONL
    -> HDFS
    -> Analisis Spark DataFrame
    -> Tokenizer
    -> StopWordsRemover bahasa Indonesia
    -> NGram
    -> HashingTF unigram dan bigram
    -> VectorAssembler
    -> IDF
    -> StringIndexer
    -> Multinomial Naive Bayes
    -> Evaluasi dan model tersimpan di HDFS
```

## Berkas utama

| Berkas | Fungsi |
|---|---|
| `analisis_detik_spark.py` | Empat analisis Spark DataFrame: distribusi kategori, kualitas dan panjang judul, tren bulanan, serta kata dominan per kategori. |
| `naive_bayes_detik_mllib.py` | Pelatihan dan evaluasi Multinomial Naive Bayes menggunakan Spark MLlib. |
| `demo_detik_nb.py` | Demo prediksi judul baru menggunakan model yang tersimpan di HDFS. |
| `web_demo_detik.py` | Web demo lokal satu halaman untuk klasifikasi judul dan tiga probabilitas teratas. |
| `tcp_proxy.py` | Proxy untuk meneruskan `localhost:8000` ke web demo di container `spark-master`. |
| `Hasil_Spark_Detik_2026-12-09.md` | Ringkasan hasil eksekusi, evaluasi, kesalahan terbanyak, dan keterbatasan. |

## Lingkungan eksekusi

Hasil pada repositori ini diperoleh menggunakan:

- Hadoop 3.4.3 dalam Docker.
- Apache Spark 3.5.6 dalam Docker.
- Spark standalone melalui `spark://spark-master:7077`.
- HDFS melalui `hdfs://namenode:8020`.
- `numpy` pada container Spark untuk kebutuhan PySpark MLlib.

Nama container dan port dapat berbeda pada lingkungan lain. Sesuaikan alamat HDFS dan Spark dengan konfigurasi yang digunakan.

## Cara menjalankan

Simpan dataset di HDFS:

```powershell
docker cp detik_news_cleaned.jsonl namenode:/tmp/
docker exec -u hadoop namenode hdfs dfs -mkdir -p /proyek_akhir_berita
docker exec -u hadoop namenode hdfs dfs -put /tmp/detik_news_cleaned.jsonl /proyek_akhir_berita/
docker exec -u hadoop namenode hdfs dfs -ls -h /proyek_akhir_berita/
```

Jalankan analisis Spark:

```powershell
docker cp analisis_detik_spark.py spark-master:/tmp/
docker exec -e HADOOP_USER_NAME=hadoop spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /tmp/analisis_detik_spark.py
```

Jalankan pelatihan dan evaluasi Naive Bayes:

```powershell
docker cp naive_bayes_detik_mllib.py spark-master:/tmp/
docker exec -e HADOOP_USER_NAME=hadoop spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /tmp/naive_bayes_detik_mllib.py
```

Jalankan demo dengan tiga judul contoh:

```powershell
docker cp demo_detik_nb.py spark-master:/tmp/
docker exec -e HADOOP_USER_NAME=hadoop spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /tmp/demo_detik_nb.py
```

Demo juga dapat menerima judul dari argumen atau dijalankan secara interaktif:

```powershell
docker exec -e HADOOP_USER_NAME=hadoop spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /tmp/demo_detik_nb.py "timnas indonesia menang melawan thailand"
docker exec -it -e HADOOP_USER_NAME=hadoop spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /tmp/demo_detik_nb.py --interaktif
```

Jalankan web demo lokal:

```powershell
docker cp web_demo_detik.py spark-master:/tmp/
docker exec -d -e HADOOP_USER_NAME=hadoop spark-master sh -c '/opt/spark/bin/spark-submit --master spark://spark-master:7077 /tmp/web_demo_detik.py > /tmp/web_demo.log 2>&1'
docker rm -f detik-web-proxy
docker run -d --name detik-web-proxy --network bigdata-hadoop_default -p 8000:8000 -v "${PWD}:/app" --entrypoint python3 apache/spark:3.5.6 /app/tcp_proxy.py
```

Setelah model selesai dimuat, buka `http://localhost:8000`. Log web demo dapat diperiksa dengan:

```powershell
docker exec spark-master tail -n 50 /tmp/web_demo.log
```

## Hasil evaluasi

| Metrik | Nilai |
|---|---:|
| Accuracy | 0,7956 |
| Weighted precision | 0,7974 |
| Weighted recall | 0,7956 |
| Weighted F1-score | 0,7962 |
| Macro F1-score | 0,749 |

Dari 18.171 data test, model memprediksi 14.456 data dengan benar dan 3.715 data dengan salah.

Kategori dengan F1-score tertinggi adalah `hot` sebesar 0,863 dan `news` sebesar 0,856. Kategori dengan F1-score terendah adalah `health` sebesar 0,621 dan `travel` sebesar 0,651.

Kesalahan terbanyak adalah kategori `finance` yang diprediksi sebagai `news`, sebanyak 310 data. Hal ini menunjukkan tumpang tindih kata antara kategori `finance` dan kategori umum `news`.

## Keterbatasan

1. Model hanya menggunakan judul berita, bukan isi artikel lengkap.
2. Distribusi kategori tidak seimbang; kategori `news` mencakup 35,58% data, sedangkan `sport` hanya 2,68%.
3. Kategori `news` dan `hot` bersifat umum sehingga topiknya dapat tumpang tindih dengan kategori lain.
4. Dataset berasal dari Januari–Juni 2020 sehingga banyak judul berkaitan dengan pandemi COVID-19.
5. Kata seperti “corona” muncul pada banyak kategori dan dapat mengurangi ketegasan batas antar-kategori.
6. Performa kategori `health` dan `travel` masih lebih rendah dibandingkan kategori lain.

## Kontribusi

- Gerizt Geovany Saragih Sumbayak — tahap machine learning: pelatihan Spark MLlib, evaluasi, penyimpanan model, dan demo prediksi.

Kontribusi anggota kelompok lain dapat ditambahkan setelah pembagian kontribusi final disepakati.

## Catatan repositori

Repositori ini tidak menyertakan dataset mentah, model hasil pelatihan, output prediksi, log lengkap, kredensial, atau berkas `.env`.
