import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import library PySpark asli dari Colab kamu
from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, hour
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml import Pipeline

# --- 1. KONFIGURASI HALAMAN WEB ---
st.set_page_config(
    page_title="E-Commerce Intelligence Dashboard (PySpark)", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk memperindah tampilan kotak metrik
st.markdown("<style>.metric-box { background-color: #394b5a; padding: 20px; border-radius: 10px; border-left: 5px solid #4A90E2; box-shadow: 2px 2px 5px rgba(0,0,0,0.05); } .main-title { color: #1E3A8A; font-weight: bold; }</style>", unsafe_allow_html=True)

# --- 2. INISIALISASI SPARK SESSION & PEMBACAAN DATA ---
@st.cache_resource
def init_spark():
    # Membuat session Spark lokal di komputer kamu
    spark = SparkSession.builder \
        .appName("EcommerceStreamlitApp") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
        .getOrCreate()
    return spark

# UBAH DI SINI: Ganti dari @st.cache_data menjadi @st.cache_resource
@st.cache_resource
def load_data_with_spark():
    spark = init_spark()
    
    # Membaca CSV menggunakan PySpark seperti di Google Colab
    sdf = spark.read.csv("e-commerce.csv", header=True, inferSchema=True)
    
    # Data Preprocessing dengan PySpark
    sdf = sdf.dropDuplicates()
    sdf = sdf.fillna({"brand": "unknown", "category_code": "unknown"})
    
    # Membuat kolom label (1 untuk purchase, 0 untuk lainnya)
    sdf = sdf.withColumn("label", when(col("event_type") == "purchase", 1).otherwise(0))
    
    # Membuat fitur jam menggunakan fungsi hour dari PySpark
    sdf = sdf.withColumn("hour", hour(col("event_time")))
    
    return sdf

try:
    # sdf singkatan dari Spark DataFrame
    sdf = load_data_with_spark()
except Exception as e:
    st.error(f"Gagal membaca file atau inisialisasi PySpark: {e}")
    st.stop()


# --- KEBUTUHAN LOOKUP & SIDEBAR (Dikonversi ringkas ke Pandas khusus untuk UI web) ---
@st.cache_resource
def get_ui_helper_data():
    # Mengambil sampel data unik agar UI web selectbox tidak berat
    spark = init_spark()
    
    # Menghitung metrik agregasi utama langsung via PySpark
    view_c = sdf.filter(col("event_type") == "view").count()
    purchase_c = sdf.filter(col("event_type") == "purchase").count()
    
    # Menghitung total revenue via PySpark agg sum
    total_rev = sdf.filter(col("event_type") == "purchase").agg({"price": "sum"}).collect()[0][0]
    total_rev = total_rev if total_rev else 0.0
    
    total_rows = sdf.count()
    
    # Mengambil list product_id unik untuk selectbox web
    product_list = [row['product_id'] for row in sdf.select("product_id").distinct().orderBy("product_id").collect()]
    
    return view_c, purchase_c, total_rev, total_rows, product_list

view_count, purchase_count, total_revenue, total_data, pilihan_product = get_ui_helper_data()


with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3081/3081559.png", width=80)
    st.markdown("## **E-Commerce Control Panel**")
    st.write("Dashboard Big Data Engine bertenaga **Apache PySpark** dan **Streamlit**.")
    st.write("---")
    st.markdown("### **Informasi Dataset:**")
    st.info(f"📁 Total Baris Big Data: **{total_data:,}**\n\nFitur: Kategori, Brand, Harga, Waktu")

st.markdown("<h1 class='main-title'>E-Commerce Analytics Dashboard (PySpark Engine)</h1>", unsafe_allow_html=True)
st.write("Analisis statistik perilaku konsumen diproses secara terdistribusi.")

# --- 3. BAGIAN 1: DASHBOARD ANALISIS (METRIK & GRAFIK) ---
col1, col2, col3 = st.columns(3)

with col1:
    conversion_rate = (purchase_count / view_count) * 100 if view_count > 0 else 0
    st.markdown(f"""
        <div class='metric-box'>
            <p style='color: #FFFFFF; font-size: 14px; margin: 0;'>CONVERSION RATE</p>
            <h3 style='color: #FFFFFF; margin: 5px 0;'>{conversion_rate:.2f} %</h3>
        </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
        <div class='metric-box' style='border-left-color: #10B981;'>
            <p style='color: #FFFFFF; font-size: 14px; margin: 0;'>TOTAL REVENUE</p>
            <h3 style='color: #FFFFFF; margin: 5px 0;'>${total_revenue:,.2f}</h3>
        </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
        <div class='metric-box' style='border-left-color: #F59E0B;'>
            <p style='color: #FFFFFF; font-size: 14px; margin: 0;'>TOTAL INTERAKSI</p>
            <h3 style='color: #FFFFFF; margin: 5px 0;'>{total_data:,} Baris</h3>
        </div>
    """, unsafe_allow_html=True)

st.write(" ")

col_graph1, col_graph2 = st.columns(2)

with col_graph1:
    st.subheader("Customer Journey Funnel")
    # Mengelompokkan data via PySpark lalu ditarik ke Pandas hanya saat digambar grafik (.toPandas())
    funnel_pd = sdf.groupBy("event_type").count().toPandas()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x='event_type', y='count', data=funnel_pd, palette="Blues_r", ax=ax)
    sns.despine()
    st.pyplot(fig)

with col_graph2:
    st.subheader("Jam Aktivitas Pengguna")
    # Mengelompokkan data aktivitas per jam via PySpark
    activity_pd = sdf.groupBy("hour").count().orderBy("hour").toPandas()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.lineplot(x='hour', y='count', data=activity_pd, color="#4A90E2", linewidth=2.5, ax=ax)
    plt.fill_between(activity_pd['hour'], activity_pd['count'], color="#4A90E2", alpha=0.1)
    plt.xticks(range(0, 24, 2))
    sns.despine()
    st.pyplot(fig)

# --- 4. BAGIAN 2: PYSPARK MACHINE LEARNING (DENGAN PENYEIMBANG DATA) ---
# --- 4. BAGIAN 2: PYSPARK MACHINE LEARNING (ANTI-ERROR PY4JJAVA) ---
st.write("---")
st.markdown("<h2 class='main-title'>Purchase Predictor Simulator Engine (PySpark MLlib)</h2>", unsafe_allow_html=True)
st.write("Simulasi klasifikasi bertenaga Random Forest Classifier dengan metrik evaluasi mendalam.")

@st.cache_resource
def train_and_evaluate_pyspark_rf():
    # 1. Menghitung Bobot untuk Mengatasi Data Imbalance (Biar sensitif)
    counts = sdf.groupBy("label").count().collect()
    count_dict = {row["label"]: row["count"] for row in counts}
    total_samples = count_dict.get(0, 1) + count_dict.get(1, 1)
    weight_0 = total_samples / (2.0 * count_dict.get(0, 1))
    weight_1 = total_samples / (2.0 * count_dict.get(1, 1))
    balanced_sdf = sdf.withColumn("weight", when(col("label") == 1, weight_1).otherwise(weight_0))

    # 2. StringIndexer untuk Kategori dan Brand (Aman dari maxBins karena variasinya kecil)
    category_indexer = StringIndexer(inputCol="category_code", outputCol="categoryIndex", handleInvalid="keep")
    brand_indexer = StringIndexer(inputCol="brand", outputCol="brandIndex", handleInvalid="keep")
    
    # 3. TRIK JITU AGAR PRODUCT_ID MASUK TANPA ERROR JAVA:
    # Kita hitung rata-rata harga asli setiap produk di dataset, lalu jadikan fitur numerik murni.
    # Ini trik feature engineering legal di dunia Big Data agar model tahu "kelas harga" produk itu.
    avg_price_per_product = balanced_sdf.groupBy("product_id").agg({"price": "avg"}).withColumnRenamed("avg(price)", "product_avg_price")
    prepared_sdf = balanced_sdf.join(avg_price_per_product, on="product_id", how="left")

    # 4. Satukan Fitur ke VectorAssembler (Menggunakan rata-rata harga produk, merek, kategori, dan harga simulasi)
    assembler = VectorAssembler(
        inputCols=["product_avg_price", "brandIndex", "categoryIndex", "price"],
        outputCol="features"
    )
    
    # 5. Konfigurasi Random Forest Classifier
    rf = RandomForestClassifier(
        labelCol="label", 
        featuresCol="features", 
        weightCol="weight", 
        numTrees=30,       # Dikurangi sedikit agar training di laptop cepat & tidak kehabisan RAM Java
        maxDepth=8,
        maxBins=1000,      # Jatah longgar untuk brandIndex & categoryIndex
        seed=42
    )
    
    # Menyusun Rangkaian Pipeline
    pipeline = Pipeline(stages=[category_indexer, brand_indexer, assembler, rf])
    
    # Membagi Data Latih dan Data Uji
    train_data, test_data = prepared_sdf.randomSplit([0.8, 0.2], seed=42)
    
    # Latih Model di Sisi Spark Engine
    model_fitted = pipeline.fit(train_data)
    
    # --- HITUNG METRIK AKURASI DAN CONFUSION MATRIX ---
    predictions = model_fitted.transform(test_data)
    eval_df = predictions.select("label", "prediction").toPandas()
    
    from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
    acc = accuracy_score(eval_df['label'], eval_df['prediction'])
    cm = confusion_matrix(eval_df['label'], eval_df['prediction'])
    report = classification_report(eval_df['label'], eval_df['prediction'], output_dict=True)
    
    return model_fitted, acc, cm, report, prepared_sdf

# Jalankan fungsi utama tanpa takut Py4JJavaError
pipeline_model, akurasi, matrix_kebingungan, laporan_klasifikasi, sdf_siap = train_and_evaluate_pyspark_rf()


# --- TAMPILKAN METRIK EVALUASI MODEL DI WEB ---
col_acc1, col_acc2 = st.columns([1, 2])

with col_acc1:
    st.markdown(f"""
        <div style='background-color: #1E3A8A; padding: 20px; border-radius: 10px; text-align: center; color: white;'>
            <p style='margin: 0; font-size: 14px;'>AKURASI MODEL (TEST SET)</p>
            <h2 style='margin: 10px 0;'>{akurasi * 100:.2f} %</h2>
        </div>
    """, unsafe_allow_html=True)
    st.write(" ")
    
    presisi_beli = laporan_klasifikasi.get('1', {}).get('precision', 0.0) * 100
    st.info(f"🎯 Kemampuan model mengenali transaksi sukses dengan akurat: **{presisi_beli:.1f}%**")

with col_acc2:
    st.subheader("📊 Confusion Matrix (Tabel Kebenaran Model)")
    fig_cm, ax_cm = plt.subplots(figsize=(5, 3))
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
    plt.ylabel('Kenyataan di Lapangan')
    plt.xlabel('Tebakan Model Machine Learning')
    st.pyplot(fig_cm)


# --- FITUR INTERAKTIF SIMULATOR DI WEB INTERFACE ---
st.write(" ")
st.write("---")
st.markdown("### 🛠️ Simulator Transaksi Produk")
with st.container():
    st.write("Silakan pilih target pengujian produk di bawah ini:")
    
    product_pilihan = st.selectbox("🎯 Pilih atau Ketik Product ID Target:", pilihan_product)

    # LOOKUP DATA
    row_terpilih = sdf_siap.filter(col("product_id") == product_pilihan).limit(1).collect()[0]
    kategori_otomatis = row_terpilih['category_code']
    brand_otomatis = row_terpilih['brand']
    harga_asli = float(row_terpilih['price'])

    input_col1, input_col2 = st.columns(2)

    with input_col1:
        st.text_input("🏷️ Kategori Produk (Terdeteksi Sistem):", value=kategori_otomatis, disabled=True)
        st.text_input("🏢 Merek / Brand (Terdeteksi Sistem):", value=brand_otomatis, disabled=True)

    with input_col2:
        st.markdown(f"""
            <div style='background-color: #E0F2FE; padding: 12px; border-radius: 5px; color: #0369A1; font-size: 14px; font-weight: bold;'>
                💡 Harga Patokan Awal di Database: ${harga_asli}
            </div>
        """, unsafe_allow_html=True)
        st.write(" ")
        harga_pilihan = st.number_input("💵 Sesuaikan Nilai Harga Jual Simulasi ($):", min_value=0.0, value=harga_asli, step=1.0)

    st.write(" ")
    tombol_prediksi = st.button("🚀 Jalankan Analisis Prediksi Model Machine Learning", use_container_width=True)

    if tombol_prediksi:
        # 1. Ambil sampel baris produk asli yang sudah memiliki kolom 'product_avg_price'
        data_simulasi = sdf_siap.filter(col("product_id") == product_pilihan).limit(1)
        
        # 2. Ganti nilai harga jualnya saja dengan harga inputan baru dari user di Streamlit
        data_simulasi_terupdate = data_simulasi.withColumn(
            "price", 
            when(col("product_id") == product_pilihan, harga_pilihan).otherwise(col("price"))
        )
        
        # 3. Jalankan transformasi dan dapatkan prediksi dari pipeline model
        hasil_transformasi = pipeline_model.transform(data_simulasi_terupdate)
        
        row_hasil = hasil_transformasi.select("prediction", "probability").collect()[0]
        prediksi = row_hasil['prediction']
        probabilitas_vektor = row_hasil['probability'].toArray()
        probabilitas_beli = float(probabilitas_vektor[1])
        
        st.markdown("### 🔔 Hasil Rekomendasi Algoritma PySpark MLlib (Optimized):")
        
        if prediksi == 1.0:
            st.success(f"🔥 **POTENSI TINGGI (MEMBELI):** Berdasarkan tren big data, konsumen diproyeksikan akan bertransaksi! Skor Kepercayaan Pembelian: **{probabilitas_beli*100:.1f}%**")
            st.progress(probabilitas_beli)
        else:
            st.warning(f"💤 **POTENSI RENDAH (HANYA MELIHAT):** Konsumen kemungkinan besar mengurungkan niat beli dan beralih mencari barang lain. Peluang Transaksi Hanya: **{probabilitas_beli*100:.1f}%**")
            st.progress(probabilitas_beli)