# Klasifikasi Buah: Jeruk (Orange) vs Anggur / Grapefruit

Repositori ini berisi implementasi dari tugas UTS Machine Learning untuk membuat model klasifikasi yang dapat mengidentifikasi jenis buah (Jeruk/Orange atau Anggur/Grapefruit) berdasarkan fitur-fiturnya. Dataset yang digunakan adalah dataset `citrus.csv` yang berisi fitur-fitur seperti diameter, berat, dan nilai warna (Red, Green, Blue) dari buah tersebut.

## Tahapan Pembuatan Model Klasifikasi

Berikut adalah langkah-langkah yang dilakukan dari awal pemrosesan data hingga evaluasi, dengan membandingkan tiga model: **Decision Tree**, **Naive Bayes**, dan **Support Vector Machine (SVM)**.

### 1. Pengumpulan dan Pemahaman Data
Data dibaca dari file `citrus.csv`. Dataset ini berisi 6 kolom:
- `name` (Target/Label): Jenis buah ('orange' atau 'grapefruit').
- `diameter`: Ukuran diameter buah.
- `weight`: Berat buah.
- `red`, `green`, `blue`: Nilai intensitas warna RGB dari buah tersebut.

### 2. Pra-pemrosesan Data (Data Preprocessing)
Sebelum dimasukkan ke dalam model, data harus disiapkan agar dapat diproses oleh algoritma Machine Learning:
- **Encoding Label**: Target kelas `name` yang berupa teks (kategorikal) diubah menjadi bentuk numerik (misalnya 0 untuk grapefruit, 1 untuk orange) menggunakan `LabelEncoder`.
- **Pemisahan Fitur dan Target**: Kolom target dipisahkan dari fitur-fitur lainnya. Data fitur disebut sebagai `X` dan target disebut sebagai `y`.
- **Pembagian Data**: Data dibagi menjadi **Data Latih (Training Set)** dan **Data Uji (Testing Set)** menggunakan `train_test_split` (misalnya 80% data untuk latih dan 20% untuk uji).
- **Standarisasi Fitur (Scaling)**: Karena fitur memiliki skala ukur yang berbeda (seperti berat dan intensitas warna RGB), dilakukan standarisasi menggunakan `StandardScaler`. Langkah ini sangat krusial, terutama untuk model **Support Vector Machine (SVM)** yang sensitif terhadap skala fitur.

### 3. Pembangunan Model (Modeling)
Pada tahap ini, kita menginisialisasi tiga model klasifikasi yang akan dibandingkan:
- **Decision Tree**: Algoritma yang memprediksi nilai variabel target dengan mempelajari aturan keputusan (decision rules) sederhana yang disimpulkan dari fitur data.
- **Naive Bayes**: Menggunakan algoritma *Gaussian Naive Bayes* (karena fiturnya berupa angka kontinu/desimal) yang menerapkan teorema probabilitas Bayes dengan asumsi bahwa setiap fitur independen satu sama lain.
- **Support Vector Machine (SVM)**: Mencari *hyperplane* (bidang pemisah) terbaik yang memisahkan data kedua kelas dengan margin maksimal.

### 4. Pelatihan Model (Training)
Ketiga model tersebut diberikan input dari **Data Latih** (fitur yang sudah diskalakan dan label targetnya). Model akan belajar mengenali pola untuk membedakan karakteristik buah jeruk dengan anggur/grapefruit.

### 5. Evaluasi dan Perbandingan Model (Evaluation)
Setelah model dilatih, kemampuannya diuji dengan menggunakan **Data Uji**. Langkah-langkah evaluasi:
- Masing-masing model melakukan prediksi berdasarkan fitur dari Data Uji.
- Hasil prediksi dibandingkan dengan label sebenarnya menggunakan metrik performa seperti:
  - **Akurasi (Accuracy)**: Seberapa tepat tebakan benar secara keseluruhan.
  - **Presisi (Precision)**: Seberapa banyak buah yang ditebak 'jeruk' yang benar-benar jeruk.
  - **Recall**: Seberapa banyak jeruk asli yang berhasil ditebak sebagai 'jeruk'.
  - **F1-Score**: Rata-rata harmonik dari Presisi dan Recall.

Dari hasil perbandingan evaluasi ini, dapat ditarik kesimpulan mengenai model mana yang memiliki performa paling baik, paling stabil, dan paling sesuai untuk dataset klasifikasi *citrus* ini.

## Menjalankan Program
Untuk menjalankan program klasifikasinya, jalankan file Python berikut pada terminal/command prompt:
```bash
python klasifikasi_citrus.py
```
Program akan memuat data, memprosesnya, melatih ketiga model, dan secara otomatis mencetak laporan akurasi beserta evaluasi detail dari masing-masing model.
