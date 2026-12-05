
import streamlit as st


def apply_theme():
    st.markdown("""
        <style>
        /* ==============================
           SIDEBAR BACKGROUND
        ============================== */
        [data-testid="stSidebar"] {
            background-color: #064E3B;
        }

        /* ==============================
           SIDEBAR TEXT
        ============================== */
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label {
            color: #C9E5D1;
        }

        /* Heading */
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #FFFFFF !important;
        }

        /* ==============================
           NAVIGATION MENU
        ============================== */
        [data-testid="stSidebarNav"] a {
            border-radius: 8px;
            margin: 5px 8px;
            padding: 10px 12px;
            transition: background-color 0.2s ease;
        }

        /* Hover menu */
        [data-testid="stSidebarNav"] a:hover {
            background-color: #166534;
        }

        /* Active menu */
        [data-testid="stSidebarNav"] a[aria-current="page"] {
            background-color: #28765B;
            border-radius: 8px;
        }

        /* ==============================
           DIVIDER
        ============================== */
        [data-testid="stSidebar"] hr {
            border-color: rgba(255,255,255,0.2);
            margin-top: 22px;
            margin-bottom: 22px;
        }

        /* ==============================
           CAPTION
        ============================== */
        [data-testid="stSidebar"] .stCaption {
            color: #C9E5D1 !important;
        }

        </style>
    """, unsafe_allow_html=True)
