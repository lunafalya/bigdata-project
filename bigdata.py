import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# --- 1. KONFIGURASI HALAMAN INTERFACE ---
st.set_page_config(
    page_title="E-Commerce Intelligence Dashboard", 
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .metric-box { background-color: #1e293b; padding: 20px; border-radius: 10px; border-left: 5px solid #3b82f6; box-shadow: 2px 2px 5px rgba(0,0,0,0.1); }
    .main-title { color: #1e3a8a; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# --- 2. MEMUAT PAYLOAD DATA INTEGRITAS DARI COLAB ---
@st.cache_resource
def load_all_payload():
    try:
        with open("model_ecommerce_sempurna.pkl", "rb") as f:
            payload = pickle.load(f)
        return payload
    except Exception as e:
        st.error(f"Gagal memuat berkas 'model_ecommerce_sempurna.pkl'. Pastikan file hasil Colab ditaruh di folder yang sama: {e}")
        st.stop()

payload = load_all_payload()
pipeline_model = payload["model"]
known_categories = payload["categories"]
known_brands = payload["brands"]
metrics = payload["metrics"]
plots_data = payload["plots"]
product_catalog = payload["product_catalog"]

# --- 3. SIDEBAR CONTROL PANEL ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3081/3081559.png", width=80)
    st.markdown("## **E-Commerce Control Panel**")
    st.write("Sistem Dashboard Big Data Terintegrasi.")
    st.write("---")
    st.markdown("### **Informasi Ukuran Big Data:**")
    st.info(f"**Jumlah Baris:** {metrics['total_data']:,}\n\n📐 **Jumlah Kolom:** 9 Kolom Terproses (Termasuk Fitur Baru 'Hour' & 'Price Ratio')")

# --- 4. KONTEN UTAMA: VISUALISASI UTAMA & TABEL DATA HEAD ---
st.markdown("<h1 class='main-title'>E-Commerce Analytics & Business Intelligence Dashboard</h1>", unsafe_allow_html=True)
st.write("Analisis perilaku konsumen berdasarkan pengolahan data log event terdistribusi Apache Spark.")

# Menampilkan Sampel Head Data yang diminta pengguna
st.subheader("Ringkasan Katalog Sampel Produk (Data Head)")
st.dataframe(product_catalog.head(5), use_container_width=True)

# Layout Tiga Kotak Metrik Utama Bisnis
col_m1, col_m2, col_m3 = st.columns(3)
with col_m1:
    conversion_rate = (metrics["purchase_count"] / metrics["view_count"]) * 100 if metrics["view_count"] > 0 else 0
    st.markdown(f"<div class='metric-box'><p style='color:#FFF;margin:0;font-size:12px;'>CONVERSION RATE</p><h3 style='color:#FFF;margin:5px 0;'>{conversion_rate:.2f} %</h3></div>", unsafe_allow_html=True)
with col_m2:
    st.markdown(f"<div class='metric-box' style='border-left-color:#10b981;'><p style='color:#FFF;margin:0;font-size:12px;'>TOTAL REVENUE</p><h3 style='color:#FFF;margin:5px 0;'>${metrics['total_revenue']:,.2f}</h3></div>", unsafe_allow_html=True)
with col_m3:
    st.markdown(f"<div class='metric-box' style='border-left-color:#f59e0b;'><p style='color:#FFF;margin:0;font-size:12px;'>TOTAL LOG INTERAKSI</p><h3 style='color:#FFF;margin:5px 0;'>{metrics['total_data']:,} Baris</h3></div>", unsafe_allow_html=True)

st.write(" ")

# --- GRAFIK BARIS PERTAMA (Customer Journey Terpisah & Jam Aktivitas) ---
col_g1, col_g2 = st.columns(2)
with col_g1:
    st.subheader("Customer Journey Funnel")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    # Visualisasi barchart funnel yang memisahkan view, cart, dan purchase beneran
    sns.barplot(x='event_type', y='count', data=plots_data["funnel"], palette="Blues_r", ax=ax)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=9, weight='bold')
    sns.despine()
    st.pyplot(fig)
with col_g2:
    st.subheader("Jam Aktivitas Pengguna")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.lineplot(x='hour', y='count', data=plots_data["activity"], color="#3b82f6", linewidth=2.5, ax=ax)
    plt.fill_between(plots_data["activity"]['hour'], plots_data["activity"]['count'], color="#3b82f6", alpha=0.1)
    sns.despine()
    st.pyplot(fig)

# --- GRAFIK BARIS KEDUA (TOP 10 BRANDS BAR CHART) ---
st.write(" ")
st.subheader("Teori Distribusi Pasar: Top 10 Brand Terpopuler")
fig_brand, ax_brand = plt.subplots(figsize=(12, 3.5))
sns.barplot(x='brand', y='count', data=plots_data["top_brands"], palette="viridis", ax=ax_brand)
plt.xticks(rotation=45)
sns.despine()
st.pyplot(fig_brand)

# --- 5. PANEL EVALUASI MACHINE LEARNING: CONFUSION MATRIX ---
st.write("---")
st.markdown("<h2 class='main-title'>Model Machine Learning Evaluation</h2>", unsafe_allow_html=True)
st.write("Di mana penggunaan **Random Forest**? Model diletakkan di server backend untuk mempelajari relasi antara harga barang, rata-rata pasar, kategori, dan brand produk guna memprediksi perilaku checkout pembeli secara real-time.")

col_eval1, col_eval2 = st.columns([1, 1.2])
with col_eval1:
    st.markdown("### Grafik Confusion Matrix Model")
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
    sns.heatmap(metrics["confusion_matrix"], annot=True, fmt="d", cmap="Blues", 
                xticklabels=["Prediksi View", "Prediksi Beli"], 
                yticklabels=["Aktual View", "Aktual Beli"], ax=ax_cm)
    st.pyplot(fig_cm)
with col_eval2:
    st.markdown("### Penjelasan Penggunaan Random Forest")
    st.info("""
    - **Tujuan Utama:** Memprediksi kecenderungan perilaku pengguna (Apakah dia hanya akan melihat produk atau lanjut melakukan transaksi beli).
    - **Fitur Masukan (Features):** Model dilatih berdasarkan 5 metrik utama: `product_avg_price` (harga rata-rata barang), `brandIndex` (kode nomor brand), `categoryIndex` (kode nomor kategori), `price` (harga jual simulasi), dan `price_ratio` (indikator tingkat diskon).
    - **Manfaat bagi Kecerdasan Bisnis:** Perusahaan e-commerce dapat menguji sensitivitas kenaikan/penurunan harga produk sebelum meluncurkannya ke pasar secara live.
    """)

# --- 6. PANEL INTERAKTIF SIMULATOR PREDIKSI HARGA PRODUK ---
st.write("---")
st.markdown("<h2 class='main-title'>Purchase Predictor Simulator Engine</h2>", unsafe_allow_html=True)

pilihan_product = product_catalog["product_id"].tolist()

with st.container():
    product_pilihan = st.selectbox("Pilih atau Ketik Product ID Target Pengujian:", pilihan_product)

    row_terpilih = product_catalog[product_catalog["product_id"] == product_pilihan].iloc[0]
    kategori_otomatis = row_terpilih['category_code']
    brand_otomatis = row_terpilih['brand']
    harga_asli = float(row_terpilih['price'])
    avg_price_produk = float(row_terpilih['product_avg_price'])

    in_col1, in_col2 = st.columns(2)
    with in_col1:
        st.text_input("Kategori Produk Terdeteksi:", value=kategori_otomatis, disabled=True)
        st.text_input("Merek / Brand Terdeteksi:", value=brand_otomatis, disabled=True)
    with in_col2:
        st.markdown(f"<div style='background-color:#eff6ff;padding:12px;border-radius:5px;color:#1d4ed8;font-size:14px;font-weight:bold;'>💡 Harga Basis Database: ${harga_asli} (Rata-rata Pasar: ${avg_price_produk:.2f})</div>", unsafe_allow_html=True)
        st.write(" ")
        harga_pilihan = st.number_input("💵 Masukkan Nilai Simulasi Harga Jual Baru ($):", min_value=0.01, value=harga_asli, step=5.0)

    st.write(" ")
    tombol_prediksi = st.button("Hitung Estimasi Probabilitas Transaksi Konsumen", use_container_width=True)

    if tombol_prediksi:
        brand_map = {brand: idx for idx, brand in enumerate(known_brands)}
        cat_map = {cat: idx for idx, cat in enumerate(known_categories)}
        
        brand_code = brand_map.get(brand_otomatis, len(known_brands))
        cat_code = cat_map.get(kategori_otomatis, len(known_categories))
        
        def hitung_prob_simulasi(harga_cek):
            rasio_dinamis = harga_cek / avg_price_produk
            input_data = np.array([[avg_price_produk, brand_code, cat_code, harga_cek, rasio_dinamis]])
            prob_vektor = pipeline_model.predict_proba(input_data)[0]
            return float(prob_vektor[1])

        probabilitas_beli = hitung_prob_simulasi(harga_pilihan)
        prediksi_final = 1 if probabilitas_beli >= 0.50 else 0

        st.markdown("### 🔔 Hasil Keputusan Analisis Model:")
        if prediksi_final == 1:
            st.success(f"🔥 **POTENSI TINGGI (MEMBELI):** Rasio strategi harga dinilai sangat kompetitif memicu minat beli konsumen. Peluang Checkout: **{probabilitas_beli*100:.2f}%**")
            st.progress(probabilitas_beli)
        else:
            st.warning(f"💤 **POTENSI RENDAH (HANYA MELIHAT):** Harga simulasi terlalu mahal dibanding rata-rata pasar untuk segmen produk ini. Peluang Beli: **{probabilitas_beli*100:.2f}%**")
            st.progress(probabilitas_beli)
            
        # Pembangunan Komponen Kurva Interaktif Sensitivitas Harga
        st.write(" ")
        st.subheader("Kurva Sensitivitas Harga (Price Sensitivity Curve)")
        
        rentang_harga = np.linspace(max(1.0, harga_asli * 0.3), harga_asli * 1.7, 30)
        list_probabilitas = [hitung_prob_simulasi(p) for p in rentang_harga]
        
        fig_sens, ax_sens = plt.subplots(figsize=(7, 2.5))
        ax_sens.plot(rentang_harga, [p * 100 for p in list_probabilitas], color="#10b981", linewidth=2.5, marker='o', label='Tren Probabilitas Model')
        ax_sens.axvline(x=harga_pilihan, color="#ef4444", linestyle="--", label=f"Harga Pilihan Anda (${harga_pilihan})")
        
        ax_sens.set_xlabel("Simulasi Harga ($)")
        ax_sens.set_ylabel("Peluang Beli (%)")
        ax_sens.legend(loc="upper right", fontsize='small')
        sns.despine()
        st.pyplot(fig_sens)
        