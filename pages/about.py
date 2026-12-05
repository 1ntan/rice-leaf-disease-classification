
import streamlit as st


def show_about():

    # HEADER
    st.markdown("""
        <div style="
            background: linear-gradient(120deg, #173F2A, #367A4D);
            padding: 35px;
            border-radius: 18px;
            color: white;
            margin-bottom: 25px;
        ">
            <h1 style="color:white; margin:0;">
                🌾 About RiceGuard
            </h1>
            <p style="color:#E1F0E3; margin-top:10px; font-size:17px;">
                Rice Leaf Disease Classification System
            </p>
            <p style="color:#D0E5D4; font-size:14px;">
                An Intelligent Rice Leaf Disease Classification Application
                Using Deep Learning
            </p>
        </div>
    """, unsafe_allow_html=True)

    # ABOUT THE APPLICATION
    st.subheader("🌱 About the Application")

    st.write("""
        RiceGuard merupakan aplikasi klasifikasi penyakit daun padi
        berbasis Deep Learning yang dirancang untuk mengenali tiga jenis
        penyakit daun padi melalui citra digital.

        Aplikasi ini dikembangkan sebagai bagian dari penelitian yang
        membandingkan performa model Convolutional Neural Network (CNN)
        dan MobileNetV2 Transfer Learning dalam mengklasifikasikan
        penyakit daun padi.
    """)

    st.divider()

    # RESEARCH OBJECTIVES
    st.subheader("🎯 Research Objectives")

    st.write("""
        Penelitian ini bertujuan untuk:
    """)

    objectives = [
        "Mengembangkan sistem klasifikasi penyakit daun padi menggunakan Deep Learning.",
        "Membandingkan performa model CNN dan MobileNetV2.",
        "Mengevaluasi kemampuan kedua model dalam mengklasifikasikan tiga jenis penyakit daun padi."
    ]

    for objective in objectives:
        st.markdown(f"- {objective}")

    st.divider()

    # CLASSIFICATION MODELS
    st.subheader("🤖 Classification Models")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
            <div style="
                background:#FFFFFF;
                padding:24px;
                border-radius:14px;
                border:1px solid #DCE9DF;
                border-top:5px solid #28764E;
                min-height:175px;
            ">
                <h3 style="color:#245B38;">CNN</h3>
                <p style="color:#526456; font-size:14px;">
                    Convolutional Neural Network
                </p>
                <p style="color:#526456; font-size:14px;">
                    Baseline model trained from scratch
                    for rice leaf disease classification.
                </p>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div style="
                background:#FFFFFF;
                padding:24px;
                border-radius:14px;
                border:1px solid #DCE9DF;
                border-top:5px solid #28764E;
                min-height:175px;
            ">
                <h3 style="color:#245B38;">MobileNetV2</h3>
                <p style="color:#526456; font-size:14px;">
                    Transfer Learning
                </p>
                <p style="color:#526456; font-size:14px;">
                    Pre-trained deep learning model
                    adapted for rice leaf disease classification.
                </p>
            </div>
        """, unsafe_allow_html=True)

    st.divider()

    # DISEASE CATEGORIES
    st.subheader("🍃 Disease Categories")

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
            "description": "Penyakit blas yang menyerang bagian daun padi.",
            "color": "#6B9B63"
        }
    ]

    for col, disease in zip([col1, col2, col3], diseases):
        with col:
            st.markdown(f"""
                <div style="
                    background:#FFFFFF;
                    padding:20px;
                    border-radius:14px;
                    border:1px solid #DCE9DF;
                    border-left:5px solid {disease['color']};
                    min-height:185px;
                ">
                    <div style="font-size:30px;">
                        {disease['icon']}
                    </div>
                    <h4 style="color:#245B38;">
                        {disease['name']}
                    </h4>
                    <p style="color:#526456; font-size:13px;">
                        {disease['description']}
                    </p>
                </div>
            """, unsafe_allow_html=True)

    st.divider()

    # PROJECT INFORMATION
    st.subheader("📌 Project Information")

    info_col1, info_col2 = st.columns(2)

    with info_col1:
        st.markdown("""
            **Application Name**

            RiceGuard

            **Research Topic**

            Rice Leaf Disease Classification
        """)

    with info_col2:
        st.markdown("""
            **Deep Learning Models**

            CNN & MobileNetV2

            **Number of Classes**

            3 Rice Leaf Disease Classes
        """)

    # FOOTER
    st.markdown("""
        <div style="
            background:#E7F1E8;
            padding:18px;
            border-radius:12px;
            text-align:center;
            margin-top:30px;
        ">
            <p style="color:#245B38; margin:0; font-size:13px;">
                🌿 RiceGuard | Rice Leaf Disease Classification
            </p>
            <p style="color:#647568; margin:5px 0 0 0; font-size:12px;">
                Powered by Deep Learning
            </p>
        </div>
    """, unsafe_allow_html=True)
