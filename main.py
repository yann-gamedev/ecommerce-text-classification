import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

def bersihkan_teks(teks):
    teks = teks.lower()
    teks = re.sub(r'[^\w\s]', ' ', teks)
    teks = re.sub(r'\d+', '', teks)
    teks = teks.strip()
    return teks

print("Memuat dataset...")
df = pd.read_csv("data_produk.csv")

jumlah_kategori = df['category'].value_counts()
kategori_valid = jumlah_kategori[jumlah_kategori >= 4].index

df = df[df['category'].isin(kategori_valid)]
print(f"Jumlah baris setelah difilter: {len(df)} baris (Hanya fokus ke produk utama)")

df['teks_gabungan'] = df['item_name'] + " " + df['description']
df['teks_bersih'] = df['teks_gabungan'].apply(bersihkan_teks)

x = df['teks_bersih']
y = df['category']

print("\nMembagi data menjadi Training dan Testing (80:20)...")
X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.20, random_state=42, stratify=y
)

vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("\nMelatih Model Naive Bayes...")
model = MultinomialNB(alpha=0.5)
model.fit(X_train_vec, y_train)

print("\n Mengevaluasi Model...")
y_pred = model.predict(X_test_vec)

print(f"\nAkurasi Model Sekarang: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Detail Akurasi per Kategori:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\n UJI COBA PREDIKSI TEKS BARU")
teks_baru = [
    "Terbuat dari bahan denim tebal yang nyaman dipakai untuk hangout.",
    "Lengan panjang dengan motif kotak-kotak, cocok untuk acara formal.",
    "Alas kaki yang empuk untuk berlari atau gaya kasual harian."
]

teks_baru_clean = [bersihkan_teks(t) for t in teks_baru]
teks_baru_vec = vectorizer.transform(teks_baru_clean)
prediksi_baru = model.predict(teks_baru_vec)

for teks_asli, teks_bersih, hasil in zip(teks_baru, teks_baru_clean, prediksi_baru):
    print(f"Teks input: '{teks_asli}'\nPrediksi --> {hasil}\n")

import joblib
joblib.dump(model, 'model_produk_naive_bayes.pkl')
joblib.dump(vectorizer, 'vectorizer_produk.pkl')

print("Model dan Vectorizer berhasil disimpan!")