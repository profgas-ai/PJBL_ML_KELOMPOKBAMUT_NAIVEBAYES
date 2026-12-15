# Cara Menjalankan Aplikasi Streamlit

## 1. Export Model dari Notebook

Buka `Klasifikasi_Niat_Pembelian_NaiveBayes.ipynb` di Jupyter/Colab, lalu jalankan **cell terakhir (cell 28)** untuk export model:

```python
## Export Model dan Preprocessor untuk Aplikasi Streamlit
import joblib

# Export CategoricalNB terbaik (model utama)
joblib.dump(cnb_tuned, 'model_naivebayes.pkl')
print("✓ Model disimpan: model_naivebayes.pkl")
```

File `model_naivebayes.pkl` akan muncul di folder yang sama dengan notebook.

---

## 2. Pastikan Struktur Folder

```
project ml/
├── app.py                              ← aplikasi Streamlit
├── model_naivebayes.pkl                ← hasil export dari notebook
├── Klasifikasi_Niat_Pembelian_NaiveBayes.ipynb
├── online_shoppers_intention.csv
└── submit/
    └── requirements.txt                ← sudah ditambah streamlit
```

---

## 3. Install Streamlit

Buka terminal/command prompt di folder `project ml`, lalu:

```bash
pip install streamlit==1.31.0
```

Atau install semua dependencies sekaligus:

```bash
pip install -r submit/requirements.txt
```

---

## 4. Jalankan Aplikasi

Di terminal/command prompt, pastikan lokasi di folder `project ml`, lalu:

```bash
streamlit run app.py
```

Browser otomatis terbuka di `http://localhost:8501`. Kalau tidak otomatis, buka URL itu manual.

---

## 5. Demo Presentasi

### Contoh Input untuk Pembeli (prediksi = 1):
- **PageValues**: 25 (fitur paling berpengaruh)
- **ProductRelated**: 30
- **ProductRelated_Duration**: 1200
- **BounceRates**: 0.001
- **ExitRates**: 0.02
- **Month**: Nov
- **VisitorType**: Returning_Visitor
- **Weekend**: False
- Sisanya: default

### Contoh Input untuk Tidak Membeli (prediksi = 0):
- **PageValues**: 0 (hampir pasti tidak membeli)
- **BounceRates**: 0.15
- **ExitRates**: 0.18
- **ProductRelated**: 2
- **ProductRelated_Duration**: 50
- Sisanya: default

---

## 6. Stop Aplikasi

Tekan `Ctrl+C` di terminal.

---

## Troubleshooting

**Error: `model_naivebayes.pkl` tidak ditemukan**
→ Jalankan cell 28 di notebook dulu untuk export model.

**Error: `ModuleNotFoundError: No module named 'streamlit'`**
→ Install: `pip install streamlit==1.31.0`

**Port 8501 sudah dipakai**
→ Jalankan dengan port lain: `streamlit run app.py --server.port 8502`

---

## Fitur Aplikasi

✅ Input manual 17 fitur via form interaktif
✅ Prediksi real-time: Pembeli / Tidak Membeli
✅ Probabilitas kedua kelas
✅ Insight otomatis per hasil prediksi
✅ Info model (F1 0.5789, akurasi 0.8480, confusion matrix)
✅ Help text untuk tiap fitur
