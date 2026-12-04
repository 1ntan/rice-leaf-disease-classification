
import streamlit as st


def show_dashboard():

    # HEADER
    st.markdown("""
        <div style="
            background: linear-gradient(120deg, #173F2A, #367A4D);
            padding: 32px;
            border-radius: 18px;
            color: white;
            margin-bottom: 25px;
        ">
            <h1 style="color: white; margin: 0;">
                🌾 Rice Leaf Disease Dashboard
            </h1>
            <p style="color: #E1F0E3; margin-top: 10px;">
                Smart Detection and Analysis of Rice Leaf Diseases
            </p>
            <p style="color: #D0E5D4; font-size: 14px;">
                CNN & MobileNetV2 Based Classification System
            </p>
        </div>
    """, unsafe_allow_html=True)

    # INTRODUCTION
    st.subheader("Welcome to RiceGuard!")

    st.write("""
        RiceGuard merupakan aplikasi klasifikasi penyakit daun padi
        menggunakan teknologi Deep Learning dengan membandingkan
        performa model CNN dan MobileNetV2.
    """)

    st.divider()

    # MODEL PERFORMANCE
    st.subheader("📊 Model Performance Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="CNN Accuracy",
            value="94.79%",
            delta="Baseline Model"
        )

    with col2:
        st.metric(
            label="MobileNetV2 Accuracy",
            value="97.92%",
            delta="+3.13%"
        )

    with col3:
        st.metric(
            label="Disease Classes",
            value="03",
            delta="Rice Leaf Diseases"
        )

    st.divider()

    # DISEASE CATEGORIES
    st.subheader("🌱 Disease Categories")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
            <div style="
                background: white;
                padding: 20px;
                border-radius: 14px;
                border-left: 5px solid #D9A441;
                min-height: 170px;
            ">
                <h3 style="color: #245B38;">🦠 Bacterial Leaf Blight</h3>
                <p style="color: #526456;">
                    Penyakit hawar daun bakteri pada tanaman padi.
                </p>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div style="
                background: white;
                padding: 20px;
                border-radius: 14px;
                border-left: 5px solid #A66B3F;
                min-height: 170px;
            ">
                <h3 style="color: #245B38;">🍂 Brown Spot</h3>
                <p style="color: #526456;">
                    Penyakit bercak cokelat yang menyerang daun padi.
                </p>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
            <div style="
                background: white;
                padding: 20px;
                border-radius: 14px;
                border-left: 5px solid #6B9B63;
                min-height: 170px;
            ">
                <h3 style="color: #245B38;">🌾 Leaf Blast</h3>
                <p style="color: #526456;">
                    Penyakit blas yang dapat menyerang bagian daun padi.
                </p>
            </div>
        """, unsafe_allow_html=True)

    st.divider()

    # ABOUT THE RESEARCH
    st.subheader("🔬 About This Research")

    st.write("""
        Penelitian ini membandingkan dua pendekatan Deep Learning,
        yaitu Convolutional Neural Network (CNN) dan MobileNetV2
        Transfer Learning untuk mengklasifikasikan tiga jenis
        penyakit pada daun padi.
    """)

    st.info(
        "Gunakan menu Klasifikasi Penyakit untuk mengunggah "
        "gambar daun padi dan melihat hasil prediksi model."
    )

    st.markdown("""
        <div style="
            background: #E7F1E8;
            padding: 15px;
            border-radius: 12px;
            text-align: center;
            margin-top: 25px;
        ">
            <p style="color: #245B38; margin: 0; font-size: 13px;">
                🌿 RiceGuard | Rice Leaf Disease Classification
            </p>
        </div>
    """, unsafe_allow_html=True)

