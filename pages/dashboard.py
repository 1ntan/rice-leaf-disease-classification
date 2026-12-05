
import streamlit as st
import textwrap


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

    card_style = """
        background: #FFFFFF;
        padding: 22px;
        border-radius: 14px;
        border: 1px solid #DCE9DF;
        border-top: 5px solid #28764E;
        min-height: 135px;
    """

    with col1:
        st.markdown(f"""
            <div style="{card_style}">
                <p style="color:#647568; margin:0;">CNN Accuracy</p>
                <h2 style="color:#245B38; margin:10px 0;">94.79%</h2>
                <p style="color:#647568; margin:0; font-size:13px;">
                    Baseline Model
                </p>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div style="{card_style}">
                <p style="color:#647568; margin:0;">MobileNetV2 Accuracy</p>
                <h2 style="color:#245B38; margin:10px 0;">97.92%</h2>
                <p style="color:#28764E; margin:0; font-size:13px;">
                    +3.13 percentage points
                </p>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
            <div style="{card_style}">
                <p style="color:#647568; margin:0;">Disease Classes</p>
                <h2 style="color:#245B38; margin:10px 0;">03</h2>
                <p style="color:#647568; margin:0; font-size:13px;">
                    Rice Leaf Diseases
                </p>
            </div>
        """, unsafe_allow_html=True)

    st.divider()


    st.divider()

    
    # DISEASE CATEGORIES
    st.subheader("🌱 Disease Categories")

    col1, col2, col3 = st.columns(3)

    diseases = [
        {
            "icon": "🦠",
            "name": "Bacterial Leaf Blight",
            "description": "Penyakit hawar daun bakteri pada tanaman padi.",
            "color": "#D9A441"
        },
        {
            "icon": "🍂",
            "name": "Brown Spot",
            "description": "Penyakit bercak cokelat yang menyerang daun padi.",
            "color": "#A66B3F"
        },
        {
            "icon": "🌾",
            "name": "Leaf Blast",
            "description": "Penyakit blas yang dapat menyerang bagian daun padi.",
            "color": "#6B9B63"
        }
    ]

    for col, disease in zip([col1, col2, col3], diseases):
        with col:
            st.markdown(f"""
                <div style="
                    background: #FFFFFF;
                    padding: 22px;
                    border-radius: 14px;
                    border: 1px solid #DCE9DF;
                    border-left: 5px solid {disease['color']};
                    min-height: 180px;
                    box-shadow: 0 3px 10px rgba(0,0,0,0.04);
                ">
                    <div style="font-size:30px;">
                        {disease['icon']}
                    </div>
                    <h3 style="
                        color:#245B38;
                        font-size:18px;
                        margin-top:12px;
                    ">
                        {disease['name']}
                    </h3>
                    <p style="
                        color:#526456;
                        font-size:14px;
                    ">
                        {disease['description']}
                    </p>
                </div>
            """, unsafe_allow_html=True)

    st.divider()

    
    
    # ABOUT THE RESEARCH
    st.subheader("🔬 About This Research")

    
    about_html = """
<div style="background-color:#F0F7F1;padding:25px;border-radius:15px;border:1px solid #D5E6D8;border-left:6px solid #28764E;">
<h3 style="color:#245B38;margin-top:0;">Rice Leaf Disease Classification</h3>
<p style="color:#455B4B;font-size:15px;line-height:1.7;">Penelitian ini membandingkan dua pendekatan Deep Learning, yaitu Convolutional Neural Network (CNN) dan MobileNetV2 Transfer Learning untuk mengklasifikasikan tiga jenis penyakit pada daun padi.</p>
<p style="color:#455B4B;font-size:14px;"><b>Models:</b> CNN &amp; MobileNetV2<br><b>Classification:</b> 3 Rice Leaf Disease Classes</p>
</div>
"""

    st.markdown(about_html, unsafe_allow_html=True)

    st.markdown(
        "<div style='height: 16px;'></div>",
        unsafe_allow_html=True
    )

    st.info(
        "💡 Gunakan menu Classification untuk mengunggah gambar daun padi dan melihat hasil prediksi model."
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




