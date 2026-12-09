# Hasil Eksekusi HDFS, Spark, dan Spark MLlib — Dataset Detik

Tanggal eksekusi: 9 Desember 2026  
Proyek: Klasifikasi Berita Indonesia dengan Naive Bayes  
Kelompok: 4

> Catatan status: hasil teknis di bawah berasal dari eksekusi nyata di komputer Gerizt menggunakan Docker Hadoop dan Spark. Dataset Detik adalah jalur yang sedang dikerjakan; konfirmasi final dari dosen mengenai penguncian dataset ini belum tercatat.

## 1. Lingkungan eksekusi

- Hadoop 3.4.3 dalam Docker: `namenode`, `datanode1`, `datanode2`, `datanode3`, `resourcemanager`, `nodemanager1`, dan `nodemanager2`.
- Apache Spark 3.5.6 dalam Docker: `spark-master`, `spark-worker-1`, dan `spark-worker-2`.
- Dataset disimpan di HDFS pada `hdfs://namenode:8020/proyek_akhir_berita/detik_news_cleaned.jsonl`.
- Ukuran dataset di HDFS: 24,2 MB.
- Spark dijalankan dengan mode standalone melalui `spark://spark-master:7077`.
- Library `numpy` dipasang pada container Spark karena dibutuhkan oleh PySpark MLlib.

## 2. Dataset

Dataset berisi judul berita Detik yang telah dibersihkan.

- Total baris input: **90.850**
- Periode data: **1 Januari–13 Juni 2020**
- Kolom teks untuk machine learning: `title_clean`
- Kolom label: `category`
- Jumlah kategori: **9**
- Kategori: `finance`, `food`, `health`, `hot`, `inet`, `news`, `oto`, `sport`, dan `travel`

Distribusi awal kategori:

| Kategori | Jumlah | Persentase |
|---|---:|---:|
| news | 32.326 | 35,58% |
| hot | 16.295 | 17,94% |
| finance | 14.133 | 15,56% |
| travel | 6.454 | 7,10% |
| inet | 5.622 | 6,19% |
| health | 4.897 | 5,39% |
| oto | 4.375 | 4,82% |
| food | 4.314 | 4,75% |
| sport | 2.434 | 2,68% |

Distribusi menunjukkan ketidakseimbangan kelas. Kategori `news` merupakan kategori terbesar, sedangkan `sport` merupakan kategori terkecil.

## 3. Analisis Spark

Empat analisis DataFrame dijalankan menggunakan Apache Spark.

### 3.1 Distribusi kategori

Hasil distribusi kategori menunjukkan dominasi kategori `news` sebesar 35,58%. Kategori terkecil adalah `sport` sebesar 2,68%. Ketidakseimbangan ini menjadi keterbatasan karena model memiliki jauh lebih banyak contoh untuk mempelajari kategori `news` dibandingkan kategori kecil.

Hasil analisis distribusi disimpan di:

`hdfs://namenode:8020/proyek_akhir_berita/analisis_distribusi_kategori`

### 3.2 Kualitas data dan panjang judul

- Judul kosong: **0**
- Kategori kosong: **0**
- Total baris: **90.850**
- Pasangan judul dan kategori unik: **90.845**
- Duplikat persis judul dan kategori: **5 baris**
- Judul yang muncul pada lebih dari satu kategori: **3 judul**

Rata-rata panjang judul tertinggi terdapat pada kategori `food`, yaitu sekitar **10,75 kata**. Rata-rata terendah terdapat pada kategori `inet`, yaitu sekitar **8,15 kata**. Secara umum, teks yang digunakan model adalah judul pendek, sehingga konteks yang tersedia untuk klasifikasi terbatas.

### 3.3 Tren jumlah berita per bulan

| Bulan | Jumlah berita |
|---|---:|
| 2020-01 | 16.279 |
| 2020-02 | 16.150 |
| 2020-03 | 18.093 |
| 2020-04 | 16.635 |
| 2020-05 | 16.359 |
| 2020-06 | 7.334 |

Jumlah berita tertinggi terdapat pada Maret 2020. Jumlah pada Juni 2020 lebih rendah karena dataset hanya mencakup data sampai 13 Juni 2020, bukan satu bulan penuh.

Hasil tren bulanan disimpan di:

`hdfs://namenode:8020/proyek_akhir_berita/analisis_tren_bulanan`

### 3.4 Kata dominan per kategori

Kata dominan teratas pada beberapa kategori adalah:

| Kategori | Kata teratas | Jumlah kemunculan |
|---|---|---:|
| finance | corona | 2.468 |
| food | makanan | 699 |
| health | corona | 2.577 |
| hot | corona | 1.658 |
| inet | corona | 845 |
| news | corona | 7.540 |
| oto | mobil | 1.205 |
| sport | 2020 | 350 |
| travel | corona | 1.023 |

Kata “corona” muncul sebagai kata dominan pada banyak kategori karena dataset berasal dari awal pandemi COVID-19 pada tahun 2020. Kemunculan kata yang sama pada berbagai kategori dapat membuat batas antar-kategori menjadi kurang tegas.

## 4. Persiapan machine learning

Sebelum pelatihan, data dibersihkan kembali dengan membuang:

- duplikat persis judul dan kategori;
- judul yang memiliki konflik label karena muncul pada lebih dari satu kategori.

Hasilnya:

- Input: **90.850 baris**
- Data siap machine learning: **90.839 baris**
- Data yang dibuang pada tahap ini: **11 baris**

Distribusi setelah pembersihan:

| Kategori | Jumlah |
|---|---:|
| finance | 14.132 |
| food | 4.314 |
| health | 4.896 |
| hot | 16.293 |
| inet | 5.621 |
| news | 32.323 |
| oto | 4.374 |
| sport | 2.434 |
| travel | 6.453 |

## 5. Pembagian data

Data dibagi menggunakan stratified split dengan perbandingan 80:20.

- Data train: **72.668 baris**
- Data test: **18.171 baris**

| Kategori | Train | Test |
|---|---:|---:|
| finance | 11.305 | 2.827 |
| food | 3.451 | 863 |
| health | 3.916 | 979 |
| hot | 13.033 | 3.259 |
| inet | 4.497 | 1.125 |
| news | 25.857 | 6.465 |
| oto | 3.500 | 875 |
| sport | 1.947 | 487 |
| travel | 5.162 | 1.291 |

Pembagian stratified membuat proporsi setiap kategori pada data train dan test tetap mirip dengan proporsi data keseluruhan.

## 6. Metode Spark MLlib

Pipeline machine learning yang digunakan:

1. `Tokenizer` untuk memecah judul menjadi kata.
2. `StopWordsRemover` dengan daftar stopword bahasa Indonesia.
3. `NGram` untuk membentuk bigram.
4. `HashingTF` untuk unigram dan bigram, masing-masing 20.000 fitur.
5. `VectorAssembler` untuk menggabungkan fitur unigram dan bigram.
6. `IDF` untuk membentuk bobot TF-IDF.
7. `StringIndexer` untuk mengubah label kategori menjadi angka.
8. `NaiveBayes` multinomial dengan smoothing 1,0.
9. `IndexToString` untuk mengubah hasil prediksi angka kembali menjadi nama kategori.

Model dilatih menggunakan data train, kemudian digunakan untuk memprediksi kategori data test.

## 7. Hasil evaluasi keseluruhan

| Metrik | Nilai |
|---|---:|
| Accuracy | **0,7956** |
| Weighted precision | **0,7974** |
| Weighted recall | **0,7956** |
| Weighted F1-score | **0,7962** |

Dari 18.171 data test, model memprediksi **14.456 data dengan benar** dan **3.715 data dengan salah**.

## 8. Hasil evaluasi per kelas

| Kategori | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| finance | 0,808 | 0,777 | 0,792 | 2.827 |
| food | 0,731 | 0,776 | 0,753 | 863 |
| health | 0,591 | 0,655 | 0,621 | 979 |
| hot | 0,859 | 0,867 | 0,863 | 3.259 |
| inet | 0,695 | 0,678 | 0,686 | 1.125 |
| news | 0,863 | 0,849 | 0,856 | 6.465 |
| oto | 0,700 | 0,722 | 0,711 | 875 |
| sport | 0,789 | 0,821 | 0,805 | 487 |
| travel | 0,649 | 0,652 | 0,651 | 1.291 |
| **Macro average** | **0,743** | **0,755** | **0,749** | **18.171** |

Kategori dengan F1-score tertinggi adalah `hot` sebesar 0,863 dan `news` sebesar 0,856. Kategori dengan F1-score terendah adalah `health` sebesar 0,621 dan `travel` sebesar 0,651.

Perbedaan antara weighted F1-score sebesar 0,7962 dan macro F1-score sebesar 0,749 menunjukkan bahwa performa model lebih baik pada kategori besar dibandingkan rata-rata performa seluruh kategori.

## 9. Kesalahan prediksi terbanyak

| Jumlah | Kategori asli | Prediksi model |
|---:|---|---|
| 310 | finance | news |
| 238 | news | finance |
| 212 | news | health |
| 164 | news | hot |
| 139 | news | travel |
| 133 | health | news |
| 114 | hot | news |
| 109 | travel | news |
| 97 | finance | travel |
| 96 | inet | news |
| 90 | news | oto |
| 86 | travel | finance |
| 85 | news | inet |
| 77 | hot | inet |
| 73 | finance | inet |

Kesalahan terbanyak adalah berita `finance` yang diprediksi sebagai `news`, yaitu sebanyak 310 data. Hal ini menunjukkan adanya tumpang tindih kata antara kategori `finance` dan kategori umum `news`.

Kategori `news` juga sering menjadi prediksi yang salah untuk kategori `health`, `hot`, `travel`, dan `inet`. Selain tumpang tindih topik, dominasi jumlah data `news` dapat memberi keuntungan awal kepada kategori tersebut saat model menghadapi judul yang ambigu.

## 10. Output yang tersimpan di HDFS

- Dataset: `hdfs://namenode:8020/proyek_akhir_berita/detik_news_cleaned.jsonl`
- Analisis distribusi kategori: `hdfs://namenode:8020/proyek_akhir_berita/analisis_distribusi_kategori`
- Analisis tren bulanan: `hdfs://namenode:8020/proyek_akhir_berita/analisis_tren_bulanan`
- Hasil prediksi: `hdfs://namenode:8020/proyek_akhir_berita/prediksi_detik_nb`
- Model Naive Bayes: `hdfs://namenode:8020/proyek_akhir_berita/model_detik_nb`

## 11. Bukti screenshot

Bukti eksekusi yang telah dikumpulkan:

- SS-1: container Hadoop dan Spark berstatus `Up`.
- SS-2: dataset JSONL tersimpan di HDFS.
- SS-3: skema dataset dan total 90.850 baris.
- SS-4: distribusi kategori.
- SS-5: kualitas data dan panjang judul per kategori.
- SS-6: tren jumlah berita per bulan dan per kategori.
- SS-7: kata dominan per kategori.
- SS-8: data siap machine learning sebanyak 90.839 baris.
- SS-9: pembagian train 72.668 dan test 18.171.
- SS-10: contoh hasil prediksi.
- SS-11: evaluasi keseluruhan.
- SS-12: confusion matrix dan classification report per kelas.
- SS-13: kesalahan prediksi terbanyak.
- SS-14: prediksi dan model tersimpan di HDFS.

## 12. Keterbatasan

1. Model hanya menggunakan judul berita, bukan isi artikel lengkap.
2. Distribusi kategori tidak seimbang, terutama dominasi kategori `news`.
3. Kategori `news` dan `hot` bersifat umum sehingga topiknya dapat tumpang tindih dengan kategori lain.
4. Dataset berasal dari Januari–Juni 2020 sehingga banyak judul berkaitan dengan pandemi COVID-19.
5. Kata seperti “corona” muncul pada banyak kategori dan dapat mengurangi ketegasan batas antar-kategori.
6. Performa kategori `health` dan `travel` masih rendah dibandingkan kategori lain.
7. Hasil ini belum dapat dibandingkan secara langsung dengan jurnal patokan karena jurnal tersebut menggunakan dataset AG News, empat kategori, serta gabungan judul dan deskripsi, sedangkan proyek ini menggunakan judul Detik dengan sembilan kategori.

## 13. Kesimpulan sementara

Pipeline HDFS, Apache Spark, dan Spark MLlib berhasil dijalankan. Model Multinomial Naive Bayes memperoleh accuracy 0,7956 dan weighted F1-score 0,7962 pada 18.171 data test. Hasil tersebut menunjukkan model mampu mengklasifikasikan sebagian besar judul berita dengan benar, tetapi performa antar-kategori belum merata. Kategori `hot` dan `news` memperoleh hasil terbaik, sedangkan `health` dan `travel` masih menjadi kategori yang paling sulit diprediksi.
