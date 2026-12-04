
import streamlit as st


def apply_theme():
    st.markdown("""
        <style>
        /* Background utama */
        .stApp {
            background-color: #F5F8F4;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: #173F2A;
        }

        [data-testid="stSidebar"] * {
            color: #FFFFFF;
        }

        /* Judul halaman */
        h1, h2, h3 {
            color: #245B38;
            font-weight: 700;
        }

        /* Kartu metric */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            padding: 20px;
            border-radius: 14px;
            border: 1px solid #E1EAE0;
            box-shadow: 0 2px 8px rgba(23, 63, 42, 0.05);
        }

        /* Tombol */
        .stButton > button {
            background-color: #245B38;
            color: #FFFFFF;
            border-radius: 9px;
            border: none;
            padding: 9px 20px;
            font-weight: 600;
        }

        .stButton > button:hover {
            background-color: #173F2A;
            color: #FFFFFF;
            border: none;
        }

        /* Garis pembatas */
        hr {
            border-color: #DCE8DC;
        }

        /* Caption */
        [data-testid="stCaptionContainer"] {
            color: #6B806F;
        }
        </style>
    """, unsafe_allow_html=True)


def show_sidebar():
    with st.sidebar:
        st.markdown("# 🌾 RiceGuard")
        st.caption("Rice Leaf Disease Classification")

        st.divider()

        st.markdown("### Navigation")
        st.write("🌱 Dashboard")
        st.write("🔍 Disease Classification")
        st.write("📊 Model Comparison")

        st.divider()

        st.caption("CNN & MobileNetV2")
        st.caption("Rice Disease Detection System")

