import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ==============================
# KONFIGURASI APLIKASI
# ==============================
st.set_page_config(
    page_title="Rice Leaf Disease Classification",
    page_icon="🌾",
    layout="wide"
)

CLASS_NAMES = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Leaf Blast"
]

# ==============================
# LOAD MODEL
# ==============================
@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model(
        "best_cnn_model.keras",
        compile=False
    )
    mobilenet = tf.keras.models.load_model(
        "MobileNetV2_Baseline_Best.keras",
        compile=False
    )
    return cnn, mobilenet

# ==============================
# PREPROCESSING
# ==============================
def prepare_image(image, model_name):
    image = image.convert("RGB")
    image = image.resize((224, 224))
    image_array = np.array(image, dtype=np.float32)

    if model_name == "CNN":
        image_array = image_array / 255.0
    else:
        image_array = preprocess_input(image_array)

    return np.expand_dims(image_array, axis=0)

# ==============================
# PREDIKSI
# ==============================
def predict(image, model_name, models):
    model = models[0] if model_name == "CNN" else models[1]
    processed = prepare_image(image, model_name)

    prediction = model.predict(processed, verbose=0)[0]
    predicted_index = int(np.argmax(prediction))

    return CLASS_NAMES[predicted_index], prediction

# ==============================
# SIDEBAR
# ==============================
st.sidebar.title("🌾 Rice Leaf Dashboard")
menu = st.sidebar.radio(
    "Menu",
    [
        "Beranda",
        "Klasifikasi Penyakit",
        "Perbandingan Model"
    ]
)

# ==============================
# HEADER
# ==============================
st.title("🌾 Rice Leaf Disease Classification")
st.caption(
    "Analisis perbandingan CNN dan MobileNetV2 "
    "untuk klasifikasi penyakit daun padi"
)

# ==============================
# LOAD MODEL
# ==============================
try:
    models = load_models()
    st.sidebar.success("Kedua model berhasil dimuat")
except Exception as e:
    st.error("Model gagal dimuat. Periksa file model dan dependencies.")
    st.exception(e)
    st.stop()

# ==============================
# BERANDA
# ==============================
if menu == "Beranda":
    st.header("Dashboard Overview")

    st.write(
        "Aplikasi ini membandingkan model CNN yang dilatih dari awal "
        "dengan MobileNetV2 menggunakan transfer learning."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("CNN Accuracy", "94.79%")
    col2.metric("MobileNetV2 Accuracy", "97.92%")
    col3.metric("Jumlah Kelas", "3")

    st.subheader("Kategori Penyakit")
    st.write("1. Bacterial Leaf Blight")
    st.write("2. Brown Spot")
    st.write("3. Leaf Blast")

    st.info(
        "Pilih menu Klasifikasi Penyakit untuk mencoba "
        "prediksi menggunakan gambar daun padi."
    )

# ==============================
# KLASIFIKASI
# ==============================
elif menu == "Klasifikasi Penyakit":
    st.header("Klasifikasi Penyakit Daun Padi")

    model_choice = st.selectbox(
        "Pilih Model",
        ["CNN", "MobileNetV2"]
    )

    uploaded_file = st.file_uploader(
        "Upload gambar daun padi",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Gambar yang diunggah",
                use_container_width=True
            )

        with col2:
            if st.button("Klasifikasikan Gambar", type="primary"):
                with st.spinner("Model sedang melakukan prediksi..."):
                    label, probabilities = predict(
                        image,
                        model_choice,
                        models
                    )

                st.success("Prediksi selesai!")
                st.subheader(f"Hasil: {label}")

                confidence = float(np.max(probabilities)) * 100
                st.metric("Confidence Score", f"{confidence:.2f}%")

                probability_df = pd.DataFrame({
                    "Penyakit": CLASS_NAMES,
                    "Probabilitas (%)": probabilities * 100
                })

                st.subheader("Probabilitas Setiap Kelas")
                st.bar_chart(
                    probability_df.set_index("Penyakit")
                )

# ==============================
# PERBANDINGAN MODEL
# ==============================
elif menu == "Perbandingan Model":
    st.header("Perbandingan Performa Model")

    comparison = pd.DataFrame({
        "Metrik": [
            "Accuracy",
            "Macro Precision",
            "Macro Recall",
            "Macro F1",
            "Macro AUC (OvR)",
            "Training Time (minutes)",
            "Model Size (MB)"
        ],
        "CNN": [
            94.79, 94.79, 94.79, 94.79,
            98.96, 7.01, 4.88
        ],
        "MobileNetV2": [
            97.92, 97.97, 97.92, 97.92,
            99.88, 9.47, 9.20
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Perbandingan Accuracy")
    accuracy_df = pd.DataFrame({
        "Model": ["CNN", "MobileNetV2"],
        "Accuracy (%)": [94.79, 97.92]
    })

    st.bar_chart(
        accuracy_df.set_index("Model")
    )

    st.subheader("Kesimpulan")
    st.write(
        "MobileNetV2 menghasilkan akurasi lebih tinggi, "
        "sedangkan CNN memiliki waktu training dan ukuran "
        "model yang lebih kecil."
    )

st.divider()
st.caption(
    "Rice Leaf Disease Classification | CNN vs MobileNetV2"
)

