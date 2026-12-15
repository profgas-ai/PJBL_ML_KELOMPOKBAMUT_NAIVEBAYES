import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Fungsi custom yang digunakan di notebook (harus ada sebelum load model)
def ke_int(X):
    return np.asarray(X, dtype=int)

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Niat Pembelian E-commerce",
    page_icon="🛒",
    layout="wide"
)

# Header
st.title("🛒 Klasifikasi Niat Pembelian Pengunjung E-commerce")
st.markdown("**Kelompok 4 (Bamut) - Kelas C | Metode: Naive Bayes (CategoricalNB)**")
st.markdown("---")

# Load model
@st.cache_resource
def load_model():
    if not os.path.exists('model_naivebayes.pkl'):
        st.error("❌ File model_naivebayes.pkl tidak ditemukan. Jalankan cell terakhir notebook dulu untuk export model.")
        st.stop()
    model = joblib.load('model_naivebayes.pkl')
    return model

try:
    model = load_model()
    st.success("✓ Model CategoricalNB berhasil dimuat (F1: 0.5789 | Akurasi: 0.8480)")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Info tentang model
with st.expander("ℹ️ Tentang Model"):
    st.markdown("""
    **Dataset:** UCI Online Shoppers Purchasing Intention (12.205 sesi setelah deduplikasi)
    
    **Model:** CategoricalNB dengan hyperparameter tuning
    - n_bins: 5 (diskretisasi kuantil untuk fitur numerik)
    - alpha: 2.0 (Laplace smoothing)
    
    **Metrik Evaluasi (Data Uji):**
    - Akurasi: 0.8480
    - Precision: 0.5110
    - Recall: 0.6675
    - **F1-score: 0.5789** ⭐
    - ROC-AUC: 0.8685
    
    **Confusion Matrix:**
    - True Negative: 1.815 | False Positive: 244
    - False Negative: 127 | True Positive: 255
    """)

st.markdown("### 📝 Input Data Sesi Pengunjung")
st.markdown("Masukkan 17 fitur sesi kunjungan untuk memprediksi apakah pengunjung akan melakukan pembelian.")

# Form input dengan 2 kolom
col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 🔢 Fitur Numerik")
    
    administrative = st.number_input(
        "Administrative (jumlah halaman administratif)",
        min_value=0, max_value=30, value=0, step=1,
        help="Jumlah halaman administratif yang dikunjungi"
    )
    
    administrative_duration = st.number_input(
        "Administrative Duration (detik)",
        min_value=0.0, max_value=3500.0, value=0.0, step=10.0,
        help="Total waktu di halaman administratif (detik)"
    )
    
    informational = st.number_input(
        "Informational (jumlah halaman informasi)",
        min_value=0, max_value=25, value=0, step=1,
        help="Jumlah halaman informasi yang dikunjungi"
    )
    
    informational_duration = st.number_input(
        "Informational Duration (detik)",
        min_value=0.0, max_value=2600.0, value=0.0, step=10.0,
        help="Total waktu di halaman informasi (detik)"
    )
    
    product_related = st.number_input(
        "ProductRelated (jumlah halaman produk)",
        min_value=0, max_value=750, value=18, step=1,
        help="Jumlah halaman produk yang dikunjungi"
    )
    
    product_related_duration = st.number_input(
        "ProductRelated Duration (detik)",
        min_value=0.0, max_value=65000.0, value=600.0, step=50.0,
        help="Total waktu di halaman produk (detik)"
    )
    
    bounce_rates = st.number_input(
        "BounceRates",
        min_value=0.0, max_value=0.2, value=0.003, step=0.001, format="%.4f",
        help="Persentase pengunjung yang langsung keluar (0-0.2)"
    )
    
    exit_rates = st.number_input(
        "ExitRates",
        min_value=0.0, max_value=0.2, value=0.025, step=0.001, format="%.4f",
        help="Persentase tampilan halaman yang jadi halaman terakhir (0-0.2)"
    )
    
    page_values = st.number_input(
        "PageValues",
        min_value=0.0, max_value=400.0, value=0.0, step=1.0,
        help="Nilai rata-rata halaman sebelum transaksi (0 = tidak membeli)"
    )
    
    special_day = st.number_input(
        "SpecialDay",
        min_value=0.0, max_value=1.0, value=0.0, step=0.1, format="%.1f",
        help="Kedekatan dengan hari khusus (0=jauh, 1=sangat dekat)"
    )

with col2:
    st.markdown("#### 📋 Fitur Kategorikal")
    
    month = st.selectbox(
        "Month (bulan kunjungan)",
        options=["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        index=9,  # Nov
        help="Bulan saat sesi terjadi"
    )
    
    operating_systems = st.selectbox(
        "OperatingSystems (kode OS)",
        options=[1, 2, 3, 4, 5, 6, 7, 8],
        index=1,  # 2
        help="Kode sistem operasi (1-8)"
    )
    
    browser = st.selectbox(
        "Browser (kode browser)",
        options=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        index=1,  # 2
        help="Kode browser (1-13)"
    )
    
    region = st.selectbox(
        "Region (kode wilayah)",
        options=[1, 2, 3, 4, 5, 6, 7, 8, 9],
        index=2,  # 3
        help="Kode wilayah geografis (1-9)"
    )
    
    traffic_type = st.selectbox(
        "TrafficType (kode sumber trafik)",
        options=list(range(1, 21)),
        index=1,  # 2
        help="Kode sumber trafik (1-20)"
    )
    
    visitor_type = st.selectbox(
        "VisitorType (tipe pengunjung)",
        options=["Returning_Visitor", "New_Visitor", "Other"],
        index=0,
        help="Tipe pengunjung"
    )
    
    weekend = st.selectbox(
        "Weekend (akhir pekan?)",
        options=["False", "True"],
        index=0,
        help="Apakah kunjungan terjadi di akhir pekan?"
    )

st.markdown("---")

# Button prediksi
if st.button("🔮 Prediksi Niat Pembelian", type="primary", use_container_width=True):
    # Buat dataframe input (urutan kolom harus sama dengan training)
    input_data = pd.DataFrame({
        'Administrative': [administrative],
        'Administrative_Duration': [administrative_duration],
        'Informational': [informational],
        'Informational_Duration': [informational_duration],
        'ProductRelated': [product_related],
        'ProductRelated_Duration': [product_related_duration],
        'BounceRates': [bounce_rates],
        'ExitRates': [exit_rates],
        'PageValues': [page_values],
        'SpecialDay': [special_day],
        'Month': [month],
        'OperatingSystems': [operating_systems],
        'Browser': [browser],
        'Region': [region],
        'TrafficType': [traffic_type],
        'VisitorType': [visitor_type],
        'Weekend': [weekend]
    })
    
    # Prediksi
    try:
        prediction = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0]
        
        st.markdown("### 📊 Hasil Prediksi")
        
        if prediction == 1:
            st.success(f"### ✅ **PEMBELI**")
            st.markdown(f"**Probabilitas:** {proba[1]:.2%} akan membeli | {proba[0]:.2%} tidak membeli")
            st.info("💡 **Insight:** Pengunjung ini memiliki karakteristik pembeli. Pertimbangkan untuk memberikan insentif tambahan atau bantuan real-time.")
        else:
            st.error(f"### ❌ **TIDAK MEMBELI**")
            st.markdown(f"**Probabilitas:** {proba[0]:.2%} tidak membeli | {proba[1]:.2%} akan membeli")
            st.warning("💡 **Insight:** Pengunjung ini kemungkinan besar tidak akan membeli. Bisa dicoba remarketing atau survey untuk memahami hambatannya.")
        
        # Detail probabilitas
        with st.expander("📈 Detail Probabilitas"):
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Tidak Membeli (Kelas 0)", f"{proba[0]:.4f}")
            with col_b:
                st.metric("Membeli (Kelas 1)", f"{proba[1]:.4f}")
        
    except Exception as e:
        st.error(f"❌ Error saat prediksi: {e}")
        st.info("Pastikan semua input valid dan model sudah di-load dengan benar.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; font-size: 0.9em;'>
<b>Kelompok 4 (Bamut) - Kelas C</b><br>
Andhika Dwi Pratama · Muhammad Bagas Risllah · Muhammad Pancayandra Anugrah · Nurfaizah Rasikha<br>
Mata Kuliah Machine Learning | Metode: Naive Bayes (CategoricalNB)
</div>
""", unsafe_allow_html=True)
