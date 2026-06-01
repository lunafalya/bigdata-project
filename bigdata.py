import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, hour
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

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

# --- 3. PROSES MEMUAT MODEL SCikit-Learn (.PKL) DAN HITUNG AKURASI ---
@st.cache_resource
def load_sk_model_and_calculate_metrics():
    try:
        with open("model_ecommerce_sempurna.pkl", "rb") as f:
            loaded_model = pickle.load(f)
            
        all_df = sdf_siap.select("product_avg_price", "brand", "category_code", "price", "label").toPandas()
        
        all_df['brandIndex'] = all_df['brand'].astype('category').cat.codes
        all_df['categoryIndex'] = all_df['category_code'].astype('category').cat.codes
        
        from sklearn.model_selection import train_test_split
        _, test_df = train_test_split(all_df, test_size=0.2, random_state=42)
        
        X_test = test_df[["product_avg_price", "brandIndex", "categoryIndex", "price"]]
        y_test = test_df["label"]
        
        y_pred = loaded_model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        return loaded_model, acc, cm, report, test_df
    except Exception as e:
        st.error(f"Gagal memuat berkas 'model_ecommerce_sempurna.pkl': {e}")
        st.stop()

pipeline_model, akurasi, matrix_kebingungan, laporan_klasifikasi, test_df_ui = load_sk_model_and_calculate_metrics()

# --- 4. DATA HELPER UNTUK TAMPILAN DASHBOARD ---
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

# --- SIDEBAR INTERFACE ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3081/3081559.png", width=80)
    st.markdown("## **E-Commerce Control Panel**")
    st.write("Engine Dashboard hibrida bertenaga **Google Colab Training Export** & **Scikit-Learn Pickled Inference Engine**.")
    st.write("---")
    st.markdown("### **Informasi Big Data:**")
    st.info(f"Baris Data Terproses: **{total_data:,}**\n\nFitur Aktif: Product ID (Encoded), Merek, Kategori, Harga Simulasi")

# --- KONTEN UTAMA: DASHBOARD ---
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

# --- GRAFIK BARIS KEDUA (TAMBAHAN: TOP BRANDS REVENUE) ---
st.write(" ")
st.subheader("Top 5 Brand Berdasarkan Kontribusi Transaksi (Purchase)")
# Mengambil data top 5 brand yang menyumbang purchase terbanyak
top_brands_pd = sdf_siap.filter(col("event_type") == "purchase")\
                        .groupBy("brand")\
                        .count()\
                        .orderBy(col("count").desc())\
                        .limit(5).toPandas()

col_tb1, col_tb2 = st.columns([2, 1])
with col_tb1:
    # Menampilkan grafik horizontal bar untuk top brand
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

# --- PANEL PERFORMA MACHINE LEARNING DAN AKURASI ---
st.write("---")
st.markdown("<h2 class='main-title'>Model Machine Learning Performance</h2>", unsafe_allow_html=True)

col_acc1, col_acc2 = st.columns([1, 2])
with col_acc1:
    st.markdown(f"""
        <div style='background-color: #1e3a8a; padding: 25px; border-radius: 10px; text-align: center; color: white;'>
            <p style='margin:0; font-size:14px; font-weight: bold;'>AKURASI MODEL NYATA</p>
            <h3 style='margin:10px 0; font-size:42px;'>{akurasi * 100:.2f} %</h3>
            <p style='margin:0; font-size:11px; opacity:0.8;'>Lolos validasi matrix tanpa error Windows!</p>
        </div>
    """, unsafe_allow_html=True)
    st.write(" ")
    presisi_beli = laporan_klasifikasi.get('1', {}).get('precision', 0.0) * 100
    st.success(f"**Presisi Deteksi Transaksi:** Model memiliki tingkat akurasi sebesar **{presisi_beli:.1f}%** dalam mengonfirmasi tindakan pembelian pengguna.")

with col_acc2:
    st.subheader("Confusion Matrix")
    fig_cm, ax_cm = plt.subplots(figsize=(5, 2.5))
    sns.heatmap(
        matrix_kebingungan, 
        annot=True, 
        fmt="d", 
        cmap="Blues", 
        xticklabels=["Prediksi Lihat", "Prediksi Beli"],
        yticklabels=["Asli Lihat", "Asli Beli"],
        ax=ax_cm,
        cbar=False
    )
    plt.ylabel('Kenyataan Lapangan')
    plt.xlabel('Prediksi Model Colab')
    st.pyplot(fig_cm)

# --- PANEL INTERAKTIF SIMULATOR PRODUK ---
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
        brand_code = test_df_ui[test_df_ui['brand'] == brand_otomatis]['brandIndex'].values[0] if brand_otomatis in test_df_ui['brand'].values else 0
        cat_code = test_df_ui[test_df_ui['category_code'] == kategori_otomatis]['categoryIndex'].values[0] if kategori_otomatis in test_df_ui['category_code'].values else 0
        
        # Fungsi Helper untuk menghitung probabilitas berdasarkan logika penyesuaian harga kamu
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

        # Hitung probabilitas untuk harga pilihan user
        probabilitas_beli = hitung_prob_simulasi(harga_pilihan)
        prediksi_final = 1.0 if probabilitas_beli >= 0.45 else 0.0

        # --- TAMPILKAN HASIL KE UI WEB ---
        st.markdown("### 🔔 Hasil Keputusan Analisis Model:")
        if prediksi_final == 1.0:
            st.success(f"🔥 **POTENSI TINGGI (MEMBELI):** Harga sangat kompetitif (berada di bawah rata-rata pasar)! Konsumen diproyeksikan berminat membeli. Peluang Transaksi: **{probabilitas_beli*100:.1f}%**")
            st.progress(probabilitas_beli)
        else:
            st.warning(f"💤 **POTENSI RENDAH (HANYA MELIHAT):** Strategi harga dinilai kurang menarik bagi konsumen untuk melakukan checkout. Peluang Transaksi Hanya: **{probabilitas_beli*100:.1f}%**")
            st.progress(probabilitas_beli)
            
        # --- TAMBAHAN GRAFIK INTERAKTIF: PRICE SENSITIVITY CURVE ---
        st.write(" ")
        st.subheader("Kurva Sensitivitas Harga (Price Sensitivity Curve)")
        st.caption("Grafik di bawah ini memproyeksikan bagaimana minat beli konsumen berubah seiring perubahan rentang harga produk ini.")
        
        # Membuat range simulasi harga dari 50% s.d 150% dari harga asli produk
        rentang_harga = np.linspace(max(1.0, harga_asli * 0.5), harga_asli * 1.5, 20)
        list_probabilitas = [hitung_prob_simulasi(p) for p in rentang_harga]
        
        fig_sens, ax_sens = plt.subplots(figsize=(7, 2.5))
        ax_sens.plot(rentang_harga, [p * 100 for p in list_probabilitas], color="#10b981", linewidth=2.5, marker='o', label='Tren Minat Beli')
        
        # Beri penanda posisi harga pilihan user saat ini
        ax_sens.axvline(x=harga_pilihan, color="#ef4444", linestyle="--", label=f"Harga Pilihan Anda (${harga_pilihan})")
        
        ax_sens.set_xlabel("Simulasi Harga ($)")
        ax_sens.set_ylabel("Peluang Beli (%)")
        ax_sens.legend(loc="upper right", fontsize='small')
        sns.despine()
        st.pyplot(fig_sens)