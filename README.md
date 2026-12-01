# Prediksi Harga Saham BBCA dengan SimpleRNN dan LSTM

## 1. Introduction

Repositori ini berisi praktik Deep Learning untuk data sekuensial, yaitu membandingkan SimpleRNN, LSTM, dan baseline naif dalam memprediksi harga penutupan harian saham BBCA. Seluruh kode ada dalam satu notebook (`RNN_LSTM_BBCA.ipynb`) yang dijalankan di Google Colab. Dokumentasi ini mengikuti urutan: Introduction, Case Description, Data Description, Performance Analysis, dan Coding.

## 2. Case Description

Masalah yang saya pilih adalah peramalan harga penutupan harian saham BBCA (Bank Central Asia) di Bursa Efek Indonesia. Harga saham adalah contoh data sekuensial karena harga hari ini dipengaruhi pergerakan hari-hari sebelumnya, seperti tren dan momentum, sehingga model yang punya memori seperti RNN dan LSTM cocok dicoba. Tugas modelnya adalah memprediksi harga penutupan hari berikutnya dari harga penutupan 60 hari terakhir, lalu membandingkan SimpleRNN, LSTM, dan baseline sederhana (harga besok sama dengan harga hari ini). Proyek ini hanya untuk pembelajaran dan bukan saran investasi.

## 3. Data Description

Data yang saya pakai adalah riwayat harga harian saham BBCA (kode BBCA.JK) dari Yahoo Finance (https://finance.yahoo.com/quote/BBCA.JK/history), diambil langsung di Google Colab lewat library yfinance dari 1 Januari 2015 sampai data terbaru, sekitar 2931 hari perdagangan (periode 2015-01-02 sampai 2026-12-01). Fitur yang dipakai hanya harga penutupan (Close). Data dibagi berdasarkan urutan waktu, 70% untuk latih, 15% untuk validasi, dan 15% untuk uji, lalu dinormalisasi dengan MinMax scaler yang hanya di-fit pada data latih supaya tidak ada kebocoran data. Setelah itu data dipotong menjadi window 60 hari sebagai input dan harga hari berikutnya sebagai target.

Bentuk data setelah dipotong menjadi window: X_train (1991, 60, 1), X_val (440, 60, 1), dan X_test (440, 60, 1).

## 4. Performance Analysis

Hasil pada data uji (harga dikembalikan ke skala rupiah dengan inverse_transform):

| Model | MAE (rupiah) | RMSE (rupiah) | MAPE (%) |
|---|---|---|---|
| Naif (kemarin) | 107 | 148 | 1,57 |
| SimpleRNN | 128 | 180 | 1,89 |
| LSTM | 241 | 302 | 3,55 |

Analisis

Pada data uji, model dengan error terkecil adalah baseline naif, dengan MAE sekitar 107 rupiah, RMSE 148, dan MAPE 1,57%. Sebagai pembanding, SimpleRNN punya MAPE 1,89% dan LSTM 3,55%.

SimpleRNN justru sedikit lebih baik dari LSTM. Kemungkinan LSTM belum optimal dengan pengaturan yang saya pakai (64 unit, dropout 0,2, early stopping), dan datanya tidak terlalu banyak untuk model dengan parameter yang lebih besar.

Kedua model tidak mengalahkan baseline naif. Ini masuk akal karena harga saham mendekati random walk, sehingga hampir semua informasi sudah ada di harga hari terakhir.

Dari grafik prediksi vs aktual dan kurva loss, [CEK GRAFIK] bentuk prediksi terhadap harga aktual serta epoch tempat early stopping berhenti ([ANGKA TIDAK DITEMUKAN], tidak dicetak di output notebook karena verbose=0).

Keterbatasan penelitian ini adalah hanya memakai satu fitur, yaitu harga penutupan, dan hanya satu kali pembagian latih, validasi, dan uji. Ke depan bisa ditambah fitur seperti volume atau indikator teknikal, dan dicoba GRU atau stacked LSTM.

Kesimpulan

Saya sudah menerapkan SimpleRNN dan LSTM untuk memprediksi harga penutupan harian saham BBCA dari 60 hari sebelumnya. Hasil terbaik didapat oleh SimpleRNN dengan MAPE 1,89% pada data uji. SimpleRNN lebih unggul dibanding LSTM. Model belum mengalahkan baseline naif, jadi untuk harga saham harian model sederhana ini belum memberi keunggulan nyata. Hasil ini hanya untuk pembelajaran dan bukan saran investasi.

## 5. Coding

Kode lengkap ada di [RNN_LSTM_BBCA.ipynb](RNN_LSTM_BBCA.ipynb) dan bisa dijalankan di Google Colab (Runtime, lalu Run all). Library yang dipakai: numpy, pandas, matplotlib, yfinance, tensorflow (keras), dan scikit-learn.

Alur notebook:

1. Pengumpulan data BBCA.JK dengan yfinance, hanya kolom Close.
2. Preprocessing: pembagian 70/15/15 berurutan waktu, MinMaxScaler (fit pada data latih), dan window 60 hari.
3. Model: satu lapisan rekuren 64 unit (SimpleRNN atau LSTM), Dropout(0.2), dan Dense(1), optimizer Adam (learning rate 1e-3), loss MSE.
4. Training: batch size 32, maksimal 60 epoch, early stopping pada val_loss dengan patience 8 dan restore_best_weights.
5. Testing: inverse_transform ke rupiah, lalu hitung MAE, RMSE, MAPE dan bandingkan dengan baseline naif.

Definisi model:

```python
def build_model(cell="lstm", units=64):
    Rec = layers.LSTM if cell == "lstm" else layers.SimpleRNN
    model = keras.Sequential([
        layers.Input(shape=(LOOKBACK, 1)),
        Rec(units),
        layers.Dropout(0.2),
        layers.Dense(1),
    ], name=cell)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return model
```
