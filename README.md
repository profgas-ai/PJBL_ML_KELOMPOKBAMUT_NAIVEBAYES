# Klasifikasi Niat Pembelian Pengunjung E-commerce menggunakan Naive Bayes

Proyek PjBL Mata Kuliah Machine Learning — Kelompok Bamut  
Kelompok : (*Bamut*)

## 1. Tentang Proyek

Proyek ini memprediksi apakah sesi kunjungan pengguna e-commerce akan berakhir
dengan transaksi pembelian. Variabel target adalah `Revenue` (0 = tidak membeli,
1 = membeli). Masalah utamanya adalah data tidak seimbang: hanya 15,47% dari
12.330 sesi yang termasuk kelas pembeli, sehingga akurasi saja tidak cukup.

Tujuan proyek:
1. Menilai seberapa baik Naive Bayes mengklasifikasikan niat pembelian.
2. Membandingkan varian GaussianNB dan CategoricalNB.
3. Membandingkan metode utama dengan dua baseline: Logistic Regression dan Decision Tree.

## 2. Metode

- **Model utama:** Naive Bayes — GaussianNB (fitur one-hot + scaling) dan
  CategoricalNB (numerik dibinning, kategorikal di-ordinal-encode).
- **Baseline:** Logistic Regression dan Decision Tree (dua model, sesuai batas tugas).
- **Penyetelan hiperparameter:** `GridSearchCV` 5-fold pada data latih saja.
  - GaussianNB: `var_smoothing` 1e-9 s.d. 1e-1 → terbaik 0,1.
  - CategoricalNB: `n_bins` 3/5/10 dan `alpha` 0,1/0,5/1,0/2,0 → terbaik 5 dan 2,0.
- **Pembagian data:** stratified 80/20, `random_state = 42` (9.764 latih / 2.441 uji).
- **Evaluasi:** accuracy, precision, recall, F1 kelas pembeli, confusion matrix,
  ROC-AUC, dan 5-fold cross-validation.

## 3. Dataset

- **Sumber:** UCI Machine Learning Repository — *Online Shoppers Purchasing Intention*
  (dataset 468).
- **Tautan:** https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
- **Lisensi:** CC BY 4.0 | **Tanggal akses:** *(isi tanggal Anda)*
- **Ukuran:** 12.330 baris × 18 kolom (17 fitur + 1 target). Setelah 125 baris
  duplikat dihapus menjadi 12.205 baris. Tidak ada missing value.
- **Fitur:** 10 numerik (mis. `PageValues`, `BounceRates`, `ExitRates`), 7 kategorikal
  (`Month`, `Browser`, `Region`, `VisitorType`, dll.).

Sitasi: Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*
[Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q

## 4. Hasil Ringkas

| Model | F1 (beli) | ROC-AUC |
|---|---|---|
| GaussianNB default | 0,2978 | 0,7502 |
| CategoricalNB default | 0,5756 | 0,8684 |
| Logistic Regression | 0,5338 | 0,8996 |
| Decision Tree | 0,5570 | 0,7423 |
| GaussianNB (tuned) | 0,5318 | 0,8418 |
| **CategoricalNB (tuned)** | **0,5782** | 0,8684 |

CategoricalNB setelah tuning memiliki F1 tertinggi, sedangkan Logistic Regression
paling baik pada accuracy dan ROC-AUC. GaussianNB default gagal karena asumsi
normalitas dilanggar oleh fitur one-hot; `var_smoothing` besar memperbaikinya.

## 5. Struktur Repositori

| Berkas | Isi |
|---|---|
| `Klasifikasi_Niat_Pembelian_NaiveBayes.ipynb` | Notebook lengkap: EDA, preprocessing, pemodelan, tuning, evaluasi |
| `online_shoppers_intention.csv` | Dataset |
| `requirements.txt` | Daftar dependensi Python |
| 
## 6. Cara Menjalankan Proyek

### A. Di Google Colab (disarankan)

1. Buka https://colab.research.google.com dan login.
2. **File → Upload notebook**, pilih `Klasifikasi_Niat_Pembelian_NaiveBayes.ipynb`.
3. Pastikan sel **"Step 2 Siapkan Dataset"** tetap ada. Sel ini otomatis mengunduh
   `online_shoppers_intention.csv` dari UCI jika file belum tersedia. Jika Anda
   sudah meletakkan CSV di folder yang sama, sel akan langsung memakainya.
4. Pilih **Runtime → Restart session**, lalu **Runtime → Run all**.
5. Tunggu sampai selesai (kurang dari 1 menit pada runtime CPU bawaan).

**Tanda berhasil:**
- Sel 3: `Dataset ditemukan : online_shoppers_intention.csv` dan `Ukuran file : 1.02 MB`.
- Sel 5: `Duplikat: 125`, `Missing value: 0`, `Korelasi BounceRates-ExitRates: 0.913`.
- Sel 22: tabel `tabel_final` berisi 6 baris model.
- Tidak ada sel yang error.

### B. Di komputer lokal

1. Unduh/kloning repo, lalu buka terminal di folder repo.
2. Install dependensi:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Pastikan `online_shoppers_intention.csv` berada di folder yang sama dengan notebook.
   Jika belum ada, sel 3 akan mengunduhnya otomatis (perlu internet).
4. Jalankan Jupyter:

   ```bash
   jupyter notebook
   ```

5. Buka notebook, lalu **Kernel → Restart & Run All Cells**.

### C. Isi `requirements.txt`

```
pandas>=1.5
numpy>=1.23
scikit-learn>=1.2
matplotlib>=3.5
seaborn>=0.12
jupyter>=1.0
```

`scikit-learn>=1.2` wajib karena kode memakai `sparse_output=False` pada `OneHotEncoder`.

## 7. Reproducibility

Seluruh proses memakai `RANDOM_STATE = 42`, split stratified 80/20, dan
`GridSearchCV` 5-fold hanya pada data latih. Data uji tidak pernah dipakai untuk
memilih hyperparameter. Menjalankan notebook dari awal sampai akhir menghasilkan
angka yang sama seperti di laporan.

## 8. Masalah Umum

| Gejala | Solusi |
|---|---|
| `FileNotFoundError: Dataset tidak ditemukan` | Aktifkan internet saat first run, atau letakkan CSV di folder notebook. |
| `ImportError: sparse_output` | Ulangi `pip install -r requirements.txt` (butuh scikit-learn ≥ 1.2). |
| Angka berbeda dari laporan | Pastikan **Restart & Run All**, bukan menjalankan sebagian sel. |
| Grafik tidak muncul | Sel 2 sudah memuat `%matplotlib inline`; jalankan ulang sel tersebut. |

Tidak ada API key, kata sandi, atau data pribadi yang dibutuhkan untuk menjalankan proyek ini.

