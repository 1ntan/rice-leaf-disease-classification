
import streamlit as st


def show_classification():

    # HEADER
    st.markdown("""
        <div style="
            background: linear-gradient(120deg, #173F2A, #367A4D);
            padding: 28px;
            border-radius: 18px;
            color: white;
            margin-bottom: 25px;
        ">
            <h1 style="color: white; margin: 0;">
                🔍 Disease Classification
            </h1>
            <p style="color: #E1F0E3; margin-top: 10px;">
                Identify rice leaf diseases using Deep Learning
            </p>
        </div>
    """, unsafe_allow_html=True)

    # INTRODUCTION
    st.subheader("Rice Leaf Image Analysis")

    st.write("""
        Unggah gambar daun padi untuk memulai proses klasifikasi.
        Sistem ini menggunakan dua model Deep Learning,
        yaitu CNN dan MobileNetV2.
    """)

    st.divider()

    # UPLOAD SECTION
    st.subheader("📤 Upload Rice Leaf Image")

    uploaded_file = st.file_uploader(
        "Pilih gambar daun padi",
        type=["jpg", "jpeg", "png"],
        help="Format gambar yang didukung: JPG, JPEG, dan PNG."
    )

    if uploaded_file is not None:

        st.success("Gambar berhasil diunggah!")

        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.image(
                uploaded_file,
                caption="Uploaded Rice Leaf Image",
                use_container_width=True
            )

        with col2:
            st.markdown("""
                <div style="
                    background: #E7F1E8;
                    padding: 20px;
                    border-radius: 14px;
                    margin-top: 10px;
                ">
                    <h3 style="color: #245B38;">
                        Image Information
                    </h3>
                    <p style="color: #526456;">
                        Your image is ready for classification.
                    </p>
                </div>
            """, unsafe_allow_html=True)

            st.write("**File name:**", uploaded_file.name)
            st.write("**File type:**", uploaded_file.type)

        st.divider()

        st.info(
            "Tahap berikutnya adalah menghubungkan tampilan ini "
            "dengan fungsi prediksi CNN dan MobileNetV2."
        )

    else:
        st.markdown("""
            <div style="
                background: white;
                padding: 35px;
                border: 2px dashed #A8C8AC;
                border-radius: 15px;
                text-align: center;
            ">
                <h2 style="color: #245B38;">🌿</h2>
                <h3 style="color: #245B38;">
                    Upload Your Rice Leaf Image
                </h3>
                <p style="color: #718273;">
                    Select an image to begin disease classification.
                </p>
            </div>
        """, unsafe_allow_html=True)

    st.divider()

    # INFORMATION
    st.subheader("Available Disease Classes")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🦠")
        st.write("**Bacterial Leaf Blight**")

    with col2:
        st.markdown("### 🍂")
        st.write("**Brown Spot**")

    with col3:
        st.markdown("### 🌾")
        st.write("**Leaf Blast**")

    st.markdown("""
        <div style="
            background: #E7F1E8;
            padding: 15px;
            border-radius: 12px;
            text-align: center;
            margin-top: 25px;
        ">
            <p style="color: #245B38; margin: 0; font-size: 13px;">
                🌿 RiceGuard | Disease Classification
            </p>
        </div>
    """, unsafe_allow_html=True)

