# Proyek Analisis Data: E-Commerce Public Dataset

Proyek akhir kelas **Belajar Fundamental Analisis Data** (Dicoding). Analisis menggunakan *E-Commerce Public Dataset* (data transaksi marketplace Brasil, Olist) untuk menjawab dua pertanyaan bisnis, lalu menyajikan hasilnya dalam dashboard interaktif Streamlit.

## Pertanyaan Bisnis
1. Kategori produk apa saja yang menjadi 10 penyumbang revenue terbesar, dan bagaimana tren revenue bulanan serta pertumbuhan MoM dari Januari 2017 sampai Agustus 2018?
2. Berapa persentase pesanan yang terlambat dari estimasi pengiriman di tiap negara bagian (minimal 100 pesanan), dan seberapa besar keterlambatan itu menurunkan rata-rata *review score*?

Analisis lanjutan (tanpa machine learning): **RFM Analysis**, **Geospatial Analysis**, dan **Binning** keterlambatan pengiriman.

## Struktur Direktori
```
submission
├── dashboard
│   ├── main_data.csv      # data hasil olahan untuk dashboard (dibuat oleh notebook)
│   └── dashboard.py       # aplikasi Streamlit
├── data                   # dataset mentah (9 berkas CSV)
├── notebook.ipynb         # proses analisis data (sudah dijalankan)
├── README.md
├── requirements.txt
└── url.txt                # tautan dashboard (Streamlit Cloud)
```

## Menjalankan Dashboard di Lokal

### 1. Siapkan environment
Menggunakan Python 3.10 atau lebih baru. Dari folder `submission`:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

(Alternatif Anaconda: `conda create --name main-ds python=3.11`, `conda activate main-ds`, lalu `pip install -r requirements.txt`.)

### 2. Jalankan aplikasi
```bash
streamlit run dashboard/dashboard.py
```
Dashboard terbuka otomatis di `http://localhost:8501`.

## Fitur Dashboard
- **Filter**: rentang tanggal pembelian, negara bagian pelanggan, dan batas minimal pesanan per negara bagian.
- **Ringkasan (KPI)**: total revenue, total pesanan, rata-rata review, dan persentase pesanan terlambat.
- **Tab Pertanyaan 1**: tren revenue bulanan dan 10 kategori teratas.
- **Tab Pertanyaan 2**: negara bagian dengan keterlambatan tertinggi dan hubungan keterlambatan dengan review.
- **Tab RFM**: segmentasi pelanggan beserta porsi pelanggan dan revenue.
- **Tab Geospasial**: peta sebaran pelanggan dan pangsa revenue per negara bagian.

## Menjalankan Ulang Notebook
Buka `notebook.ipynb` dari folder `submission` (agar jalur relatif `data/` terbaca) lalu jalankan semua sel. Sel terakhir pada tahap EDA akan membuat ulang `dashboard/main_data.csv`. Di Google Colab, unggah folder `data/` dan buat folder `dashboard/` terlebih dahulu.

## Deploy ke Streamlit Cloud (opsional)
1. Unggah folder proyek ke repositori GitHub (pastikan `dashboard/main_data.csv` dan `requirements.txt` ikut).
2. Buka https://share.streamlit.io, pilih **New app**, pilih repositori, lalu isi *Main file path* dengan `dashboard/dashboard.py`.
3. Salin tautan aplikasi yang dihasilkan ke `url.txt`.
