# Product Category Classifier

Klasifikasi kategori produk dari teks menggunakan **CountVectorizer** dan **Multinomial Naive Bayes**.

Product category classification from text using **CountVectorizer** and **Multinomial Naive Bayes**.

[Bahasa Indonesia](#bahasa-indonesia) | [English](#english)

---

## Bahasa Indonesia

### Tentang proyek

Proyek Python ini memprediksi kategori produk berdasarkan gabungan nama dan deskripsi berbahasa Indonesia. Skrip `main.py` menjalankan pelatihan, evaluasi, tiga contoh prediksi, lalu menyimpan model dan vectorizer.

Proyek berupa skrip terminal, bukan aplikasi web atau API. Label prediksi mengikuti nilai `category` dalam dataset.

### Struktur proyek

```text
category-product-classifier/
├── main.py                        # Pelatihan, evaluasi, dan contoh prediksi
├── data_produk.csv                # Dataset produk
├── model_produk_naive_bayes.pkl   # Model tersimpan
├── vectorizer_produk.pkl          # Vectorizer tersimpan
└── README.md                      # Dokumentasi Indonesia dan Inggris
```

### Dataset

Dataset saat ini berisi **100 produk** dan **36 kategori**. Kolom CSV:

| Kolom | Kegunaan |
| --- | --- |
| `item_name` | Nama produk; digunakan sebagai fitur teks |
| `description` | Deskripsi produk; digunakan sebagai fitur teks |
| `category` | Label kategori yang diprediksi |
| `price` | Harga; tidak digunakan oleh model |
| `colour` | Warna; tidak digunakan oleh model |
| `shop_name` | Nama toko; tidak digunakan oleh model |

Skrip hanya mempertahankan kategori dengan **minimal 4 baris**. Pada dataset saat ini, hasil filter adalah **63 produk dalam 10 kategori**: `Anting`, `Celana`, `Dompet`, `Gelang`, `Kemeja`, `Lipstik`, `Parfum`, `Sepatu`, `Tas`, dan `Topi`.

### Alur model

1. Baca `data_produk.csv` dan saring kategori berdasarkan jumlah baris.
2. Gabungkan `item_name` dan `description`.
3. Ubah teks menjadi huruf kecil, ganti karakter selain karakter kata dan whitespace dengan spasi, hapus digit, lalu pangkas whitespace di awal dan akhir.
4. Bagi data menjadi **80% pelatihan** dan **20% pengujian**, dengan `stratify=y` dan `random_state=42`.
5. Bentuk fitur frekuensi token menggunakan `CountVectorizer`. Vocabulary dipelajari hanya dari data pelatihan.
6. Latih `MultinomialNB(alpha=0.5)`.
7. Tampilkan akurasi serta precision, recall, F1-score, dan support per kategori melalui `classification_report`.
8. Prediksi tiga teks contoh dan simpan model beserta vectorizer menggunakan `joblib`.

### Instalasi dan menjalankan

Prasyarat: Python 3 dan `pip`. Jalankan perintah dari direktori proyek.

1. Buat virtual environment:

   ```bash
   python -m venv .venv
   ```

2. Aktifkan virtual environment sesuai sistem operasi:

   **Windows PowerShell**

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux**

   ```bash
   source .venv/bin/activate
   ```

3. Pasang dependensi:

   ```bash
   python -m pip install pandas scikit-learn joblib
   ```

4. Jalankan skrip:

   ```bash
   python main.py
   ```

Terminal menampilkan jumlah data setelah filter, hasil evaluasi, dan prediksi contoh. Setiap eksekusi melatih ulang model serta **menimpa** `model_produk_naive_bayes.pkl` dan `vectorizer_produk.pkl` dalam direktori kerja.

Dependensi belum dikunci ke versi tertentu. Jika artefak `.pkl` tidak kompatibel dengan lingkungan saat ini, latih ulang dengan `python main.py`.

### Prediksi tanpa melatih ulang

Gunakan model dan vectorizer dari proses pelatihan yang sama. Contoh berikut dapat dijalankan sebagai skrip terpisah dari direktori proyek:

```python
import re

import joblib


def bersihkan_teks(teks):
    teks = teks.lower()
    teks = re.sub(r'[^\w\s]', ' ', teks)
    teks = re.sub(r'\d+', '', teks)
    return teks.strip()


model = joblib.load("model_produk_naive_bayes.pkl")
vectorizer = joblib.load("vectorizer_produk.pkl")

teks = "Sepatu olahraga dengan alas empuk untuk berlari."
fitur = vectorizer.transform([bersihkan_teks(teks)])
print(model.predict(fitur)[0])
```

Jangan mengimpor `main.py` hanya untuk mengambil fungsi pembersihan: kode tingkat modulnya langsung menjalankan pelatihan dan menulis ulang artefak.

**Keamanan:** Muat file `.pkl` hanya dari sumber tepercaya. `joblib.load` dapat menjalankan kode saat melakukan deserialisasi.

### Batasan dan perubahan dataset

- Dataset kecil; hasil pengujian belum membuktikan kinerja pada data produksi. Nilai akurasi aktual ditampilkan saat skrip dijalankan.
- Kategori yang tersaring tidak dapat diprediksi. Model selalu memilih salah satu kategori yang dipelajari; belum ada penolakan untuk produk di luar kategori tersebut.
- Pembersihan belum mencakup stemming atau penghapusan stopword secara eksplisit.
- Untuk mengganti dataset, pertahankan header CSV serta isi `item_name`, `description`, dan `category` dengan teks yang tidak kosong. Skrip belum menangani nilai kosong secara khusus.
- Pastikan jumlah sampel dan ukuran pembagian data cukup untuk stratifikasi semua kategori. Filter minimal 4 baris saja tidak menjamin pembagian berhasil untuk setiap dataset pengganti.
- Belum ada CLI interaktif, layanan prediksi, atau pengujian otomatis dalam repositori.

### Lisensi

Proyek ini menggunakan [MIT License](LICENSE). Copyright (c) 2026 yann-gamedev.

---

## English

### About

This Python project predicts product categories from combined Indonesian product names and descriptions. The `main.py` script trains and evaluates a model, runs three sample predictions, then saves the model and vectorizer.

This is a terminal script, not a web application or API. Prediction labels retain the `category` values from the dataset.

### Project structure

```text
category-product-classifier/
├── main.py                        # Training, evaluation, and sample predictions
├── data_produk.csv                # Product dataset
├── model_produk_naive_bayes.pkl   # Saved model
├── vectorizer_produk.pkl          # Saved vectorizer
└── README.md                      # Indonesian and English documentation
```

### Dataset

The current dataset contains **100 products** across **36 categories**. CSV columns:

| Column | Purpose |
| --- | --- |
| `item_name` | Product name; used as a text feature |
| `description` | Product description; used as a text feature |
| `category` | Target category label |
| `price` | Price; not used by the model |
| `colour` | Color; not used by the model |
| `shop_name` | Shop name; not used by the model |

The script keeps only categories with **at least 4 rows**. For the current dataset, this leaves **63 products across 10 categories**: `Anting`, `Celana`, `Dompet`, `Gelang`, `Kemeja`, `Lipstik`, `Parfum`, `Sepatu`, `Tas`, and `Topi`.

### Model workflow

1. Read `data_produk.csv` and filter categories by row count.
2. Combine `item_name` and `description`.
3. Lowercase text, replace non-word and non-whitespace characters with spaces, remove digits, and strip leading and trailing whitespace.
4. Split data into **80% training** and **20% testing**, using `stratify=y` and `random_state=42`.
5. Extract token-count features with `CountVectorizer`. Learn the vocabulary from training data only.
6. Train `MultinomialNB(alpha=0.5)`.
7. Print accuracy and per-category precision, recall, F1-score, and support through `classification_report`.
8. Predict three sample texts and save the model and vectorizer with `joblib`.

### Installation and usage

Requirements: Python 3 and `pip`. Run commands from the project directory.

1. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

2. Activate it for your operating system:

   **Windows PowerShell**

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux**

   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   python -m pip install pandas scikit-learn joblib
   ```

4. Run the script:

   ```bash
   python main.py
   ```

The terminal displays the filtered row count, evaluation results, and sample predictions. Each run retrains the model and **overwrites** `model_produk_naive_bayes.pkl` and `vectorizer_produk.pkl` in the working directory.

Dependency versions are not pinned. If the included `.pkl` artifacts are incompatible with your environment, retrain them with `python main.py`.

### Prediction without retraining

Use a model and vectorizer from the same training run. Run the Python example in [Prediksi tanpa melatih ulang](#prediksi-tanpa-melatih-ulang) as a separate script from the project directory. It loads both artifacts, applies the same text cleaning used during training, and prints a category prediction.

Do not import `main.py` just to reuse its cleaning function: its module-level code immediately runs training and overwrites the artifacts.

**Security:** Only load `.pkl` files from trusted sources. `joblib.load` can execute code during deserialization.

### Limitations and dataset changes

- The dataset is small; test results do not establish production performance. Actual accuracy is printed when the script runs.
- Filtered-out categories cannot be predicted. The model always selects a learned category; it does not reject out-of-scope products.
- Text cleaning does not explicitly include stemming or stopword removal.
- To replace the dataset, preserve the CSV headers and provide non-empty text in `item_name`, `description`, and `category`. The script does not explicitly handle missing values.
- Ensure sample counts and split sizes support stratification across all categories. The minimum-4-row filter alone does not guarantee a valid split for every replacement dataset.
- The repository does not yet include an interactive CLI, prediction service, or automated tests.

### License

This project is licensed under the [MIT License](LICENSE). Copyright (c) 2026 yann-gamedev.
