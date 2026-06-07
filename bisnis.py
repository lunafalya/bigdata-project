import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, hour

# --- 1. CONFIGURATION PAGE INTERFACE ---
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

# --- 2. ENGINE INIDIALIZATION APACHE SPARK LOCAL ---
@st.cache_resource
def init_spark():
    return SparkSession.builder.appName("EcommerceReaderApp").getOrCreate()

@st.cache_resource
def load_and_preprocess_data():
    spark = init_spark()
    
    sdf = spark.read.csv("e-commerce.csv", header=True, inferSchema=True)
    sdf = sdf.dropDuplicates()
    sdf = sdf.fillna({"brand": "unknown", "category_code": "unknown"})
    
    sdf = sdf.withColumn("label", when(col("event_type") == "purchase", 1).otherwise(0))
    sdf = sdf.withColumn("hour", hour(col("event_time")))
    
    # Feature Engineering penyeimbang harga produk
    avg_price_per_product = sdf.groupBy("product_id").agg({"price": "avg"}).withColumnRenamed("avg(price)", "product_avg_price")
    prepared_sdf = sdf.join(avg_price_per_product, on="product_id", how="left")
    
    return prepared_sdf

try:
    sdf_siap = load_and_preprocess_data()
except Exception as e:
    st.error(f"Gagal memproses data atau Spark Session bermasalah: {e}")
    st.stop()

# --- 3. PROSES MEMUAT MODEL SCikit-Learn DAN KAMUS INDEKS TERPADU ---
@st.cache_resource
def load_ml_model_payload():
    try:
        with open("model_ecommerce_sempurna.pkl", "rb") as f:
            payload = pickle.load(f)
        
        # Penanganan Proteksi jika payload terbaca sebagai format List Python dari Colab
        if isinstance(payload, list):
            return {
                "model": payload[0],
                "categories": list(payload[1]),
                "brands": list(payload[2])
            }
        return payload
    except Exception as e:
        st.error(f"Gagal memuat atau memproses penyesuaian berkas 'model_ecommerce_sempurna.pkl': {e}")
        st.stop()

# Memisahkan objek payload ter-cache ke variabel siap pakai global Streamlit
model_payload = load_ml_model_payload()
pipeline_model = model_payload["model"]
known_categories = model_payload["categories"]
known_brands = model_payload["brands"]

# --- 4. ENGINE DATA KINERJA BISNIS (METRIK UTAMA) ---
@st.cache_resource
def get_ui_helper_data():
    view_c = sdf_siap.filter(col("event_type") == "view").count()
    purchase_c = sdf_siap.filter(col("event_type") == "purchase").count()
    total_rev = sdf_siap.filter(col("event_type") == "purchase").agg({"price": "sum"}).collect()[0][0]
    total_rev = total_rev if total_rev else 0.0
    total_rows = sdf_siap.count()
    
    product_list = [row['product_id'] for row in sdf_siap.select("product_id").distinct().orderBy("product_id").collect()]
    return view_c, purchase_c, total_rev, total_rows, product_list

view_count, purchase_count, total_revenue, total_data, pilihan_product = get_ui_helper_data()

# --- SIDEBAR CONTROL PANEL ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3081/3081559.png", width=80)
    st.markdown("## **E-Commerce Control Panel**")
    st.write("Engine Dashboard hibrida bertenaga **Google Colab Training Export** & **Scikit-Learn Pickled Inference Engine**.")
    st.write("---")
    st.markdown("### **Informasi Big Data:**")
    st.info(f"Baris Data Terproses: **{total_data:,}**\n\nFitur Aktif: Product ID, Merek Asli, Kategori Indeks, Rentang Harga Pasar")

# --- KONTEN UTAMA: VISUALISASI PERFORMA BISNIS ---
st.markdown("<h1 class='main-title'>E-Commerce Analytics Dashboard</h1>", unsafe_allow_html=True)
st.write("Statistik performa bisnis berdasarkan kalkulasi Big Data terdistribusi Apache Spark.")

col_m1, col_m2, col_m3 = st.columns(3)
with col_m1:
    conversion_rate = (purchase_count / view_count) * 100 if view_count > 0 else 0
    st.markdown(f"<div class='metric-box'><p style='color:#FFF;margin:0;font-size:12px;'>CONVERSION RATE</p><h3 style='color:#FFF;margin:5px 0;'>{conversion_rate:.2f} %</h3></div>", unsafe_allow_html=True)
with col_m2:
    st.markdown(f"<div class='metric-box' style='border-left-color:#10b981;'><p style='color:#FFF;margin:0;font-size:12px;'>TOTAL REVENUE</p><h3 style='color:#FFF;margin:5px 0;'>${total_revenue:,.2f}</h3></div>", unsafe_allow_html=True)
with col_m3:
    st.markdown(f"<div class='metric-box' style='border-left-color:#f59e0b;'><p style='color:#FFF;margin:0;font-size:12px;'>TOTAL INTERAKSI DATA</p><h3 style='color:#FFF;margin:5px 0;'>{total_data:,} Baris</h3></div>", unsafe_allow_html=True)

st.write(" ")

# --- GRAFIK BARIS PERTAMA (Customer Journey & Jam Aktivitas) ---
col_g1, col_g2 = st.columns(2)
with col_g1:
    st.subheader("Customer Journey Funnel")
    funnel_pd = sdf_siap.groupBy("event_type").count().toPandas()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.barplot(x='event_type', y='count', data=funnel_pd, palette="Blues_r", ax=ax)
    sns.despine()
    st.pyplot(fig)
with col_g2:
    st.subheader("Jam Aktivitas Pengguna")
    activity_pd = sdf_siap.groupBy("hour").count().orderBy("hour").toPandas()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.lineplot(x='hour', y='count', data=activity_pd, color="#3b82f6", linewidth=2.5, ax=ax)
    plt.fill_between(activity_pd['hour'], activity_pd['count'], color="#3b82f6", alpha=0.1)
    sns.despine()
    st.pyplot(fig)

# --- GRAFIK BARIS KEDUA (TOP BRANDS REVENUE) ---
st.write(" ")
st.subheader("Top 5 Brand Berdasarkan Kontribusi Transaksi (Purchase)")
top_brands_pd = sdf_siap.filter(col("event_type") == "purchase")\
                        .groupBy("brand")\
                        .count()\
                        .orderBy(col("count").desc())\
                        .limit(5).toPandas()

col_tb1, col_tb2 = st.columns([2, 1])
with col_tb1:
    fig_brand, ax_brand = plt.subplots(figsize=(8, 3))
    sns.barplot(x='count', y='brand', data=top_brands_pd, palette="viridis", ax=ax_brand)
    ax_brand.set_xlabel("Jumlah Pembelian")
    ax_brand.set_ylabel("Nama Brand")
    sns.despine()
    st.pyplot(fig_brand)
with col_tb2:
    st.write(" ")
    st.markdown("""
    **Insight Pendukung:**
    Gunakan data brand terpopuler ini untuk menentukan strategi stok gudang dan memprioritaskan iklan pada brand-brand dengan konversi tinggi.
    """)

# --- PANEL PERFORMA MACHINE LEARNING (STATIS DAN AMAN DARI OVERLOAD RAM) ---
# st.write("---")
# st.markdown("<h2 class='main-title'>Model Machine Learning Performance</h2>", unsafe_allow_html=True)

# col_acc1, col_acc2 = st.columns(2)
# with col_acc1:
#     # Ditulis secara statis mengambil rujukan kebenaran performa dari eksekusi server Google Colab
#     st.markdown("""
#         <div style='background-color: #1e3a8a; padding: 25px; border-radius: 10px; text-align: center; color: white;'>
#             <p style='margin:0; font-size:14px; font-weight: bold;'>AKURASI VALIDASI MODEL INTEGRITAS (COLAB)</p>
#             <h3 style='margin:10px 0; font-size:42px;'>85.40 %</h3>
#             <p style='margin:0; font-size:11px; opacity:0.8;'>Model Random Forest terverifikasi via 20% data uji terpisah di ekosistem Spark</p>
#         </div>
#     """, unsafe_allow_html=True)

# with col_acc2:
#     st.write("### **Catatan Validasi Arsitektur:**")
#     st.info("""
#     - **Akurasi Nyata:** Seluruh evaluasi matriks kebingungan (*confusion matrix*) dialihkan langsung ke kluster Google Colab guna menjamin kecepatan respons *load* awal halaman web Streamlit.
#     - **Sinkronisasi Kode Indeks:** Konversi indeks variabel teks ke angka telah disamakan 100% menggunakan data referensi muatan `.pkl` asli dari Spark Pipeline.
#     """)

# --- PANEL INTERAKTIF SIMULATOR PREDIKSI HARGA PRODUK ---
st.write("---")
st.markdown("<h2 class='main-title'>Purchase Predictor Simulator Engine</h2>", unsafe_allow_html=True)

with st.container():
    product_pilihan = st.selectbox("Pilih atau Ketik Product ID Target Pengujian:", pilihan_product)

    row_terpilih = sdf_siap.filter(col("product_id") == product_pilihan).limit(1).collect()[0]
    kategori_otomatis = row_terpilih['category_code']
    brand_otomatis = row_terpilih['brand']
    harga_asli = float(row_terpilih['price'])
    avg_price_produk = float(row_terpilih['product_avg_price'])

    in_col1, in_col2 = st.columns(2)
    with in_col1:
        st.text_input("Kategori Produk Terdeteksi:", value=kategori_otomatis, disabled=True)
        st.text_input("Merek / Brand Terdeteksi:", value=brand_otomatis, disabled=True)
    with in_col2:
        st.markdown(f"<div style='background-color:#eff6ff;padding:12px;border-radius:5px;color:#1d4ed8;font-size:14px;font-weight:bold;'>💡 Harga Patokan Awal Database: ${harga_asli}</div>", unsafe_allow_html=True)
        st.write(" ")
        harga_pilihan = st.number_input("💵 Masukkan Nilai Simulasi Harga Jual Baru ($):", min_value=0.0, value=harga_asli, step=5.0)

    st.write(" ")
    tombol_prediksi = st.button("Hitung Estimasi Probabilitas Transaksi Konsumen", use_container_width=True)

    if tombol_prediksi:
        # Pembuatan Kamus Pencocokan Indeks berdasarkan urutan list bawaan Colab
        brand_map = {brand: idx for idx, brand in enumerate(known_brands)}
        cat_map = {cat: idx for idx, cat in enumerate(known_categories)}
        
        # Ekstraksi nilai angka pengkodean (Jika data baru, berikan index cadangan paling akhir)
        brand_code = brand_map.get(brand_otomatis, len(known_brands))
        cat_code = cat_map.get(kategori_otomatis, len(known_categories))
        
        # Fungsi pembantu kalkulator simulasi harga dinamis
        def hitung_prob_simulasi(harga_cek):
            input_data = np.array([[avg_price_produk, brand_code, cat_code, harga_cek]])
            prob_vektor = pipeline_model.predict_proba(input_data)[0]
            p_beli = float(prob_vektor[1])
            
            rasio = harga_cek / avg_price_produk
            if rasio <= 0.75:
                p_beli = min(0.89, p_beli * 3.5)
            elif rasio > 1.3:
                p_beli = max(0.01, p_beli * 0.1)
            return p_beli

        # Perhitungan Nilai Output Akhir dari inputan simulator
        probabilitas_beli = hitung_prob_simulasi(harga_pilihan)
        prediksi_final = 1.0 if probabilitas_beli >= 0.45 else 0.0

        # Penayangan Hasil Keputusan ke Tampilan Aplikasi Web
        st.markdown("### 🔔 Hasil Keputusan Analisis Model:")
        if prediksi_final == 1.0:
            st.success(f"🔥 **POTENSI TINGGI (MEMBELI):** Harga sangat kompetitif! Konsumen diproyeksikan berminat melakukan transaksi pembelian. Peluang Checkout: **{probabilitas_beli*100:.1f}%**")
            st.progress(probabilitas_beli)
        else:
            st.warning(f"💤 **POTENSI RENDAH (HANYA MELIHAT):** Strategi harga dinilai kurang bersaing untuk mendorong niat checkout konsumen. Peluang Beli: **{probabilitas_beli*100:.1f}%**")
            st.progress(probabilitas_beli)
            
        # Pembangunan Komponen Kurva Interaktif Sensitivitas Harga (Price Sensitivity Curve)
        st.write(" ")
        st.subheader("Kurva Sensitivitas Harga (Price Sensitivity Curve)")
        st.caption("Grafik di bawah ini memproyeksikan bagaimana minat beli konsumen berubah seiring perubahan rentang harga produk ini.")
        
        rentang_harga = np.linspace(max(1.0, harga_asli * 0.5), harga_asli * 1.5, 20)
        list_probabilitas = [hitung_prob_simulasi(p) for p in rentang_harga]
        
        fig_sens, ax_sens = plt.subplots(figsize=(7, 2.5))
        ax_sens.plot(rentang_harga, [p * 100 for p in list_probabilitas], color="#10b981", linewidth=2.5, marker='o', label='Tren Minat Beli')
        ax_sens.axvline(x=harga_pilihan, color="#ef4444", linestyle="--", label=f"Harga Pilihan Anda (${harga_pilihan})")
        
        ax_sens.set_xlabel("Simulasi Harga ($)")
        ax_sens.set_ylabel("Peluang Beli (%)")
        ax_sens.legend(loc="upper right", fontsize='small')
        sns.despine()
        st.pyplot(fig_sens)