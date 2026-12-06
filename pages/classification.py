import streamlit as st
import numpy as np
import pandas as pd
import hashlib
from datetime import datetime
from PIL import Image

def show_classification(predict, models, class_names):
    # HEADER
    st.markdown("""
        <div style="
            background: linear-gradient(120deg, #064E3B, #28764E);
            padding: 28px;
            border-radius: 18px;
            margin-bottom: 25px;
        ">
            <h1 style="color:white; margin:0;">
                🔍 Disease Classification
            </h1>
            <p style="color:#E1F0E3; margin-top:10px;">
                Identify rice leaf diseases using Deep Learning
            </p>
        </div>
    """, unsafe_allow_html=True)

    # CLASSIFICATION SETTINGS
    st.subheader("⚙️ Classification Settings")
    model_choice = st.selectbox(
        "Select Deep Learning Model",
        ["CNN", "MobileNetV2"],
        key="classification_model"
    )

    # IMAGE UPLOAD
    st.subheader("📤 Upload Rice Leaf Image")
    uploaded_file = st.file_uploader(
        "Pilih gambar daun padi",
        type=["jpg", "jpeg", "png"],
        key="classification_upload",
        help="Format gambar: JPG, JPEG, PNG"
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        col1, col2 = st.columns([1, 1])
        # LEFT: IMAGE PREVIEW
        with col1:
            st.markdown("### 🖼️ Uploaded Image")
            st.image(
                image,
                caption="Rice Leaf Image",
                use_container_width=True)
            st.caption(f"File: {uploaded_file.name}")

        # RIGHT: AUTOMATIC PREDICTION
        with col2:
            st.markdown("### 🔬 Prediction Result")
            try:
                with st.spinner("Analyzing rice leaf image..."):
                    label, probabilities = predict(
                        image,
                        model_choice,
                        models)
                probabilities = np.asarray(probabilities).reshape(-1)
                confidence = float(np.max(probabilities)) * 100

                st.success("Classification completed!")
                st.markdown(f"**Predicted Disease: {label}**")
                st.metric("Confidence Score", f"{confidence:.2f}%")

                # CLASS PROBABILITIES
                probability_df = pd.DataFrame({
                    "Disease": class_names,
                    "Probability (%)": probabilities * 100})
                st.markdown("#### Class Probabilities")
                st.bar_chart(probability_df.set_index("Disease"))

                # SAVE PREDICTION TO HISTORY
                if "prediction_history" not in st.session_state:
                    st.session_state["prediction_history"] = []
                file_hash = hashlib.md5(
                    uploaded_file.getvalue()
                ).hexdigest()
                record_id = f"{file_hash}_{model_choice}"
                if st.session_state.get("last_prediction_id") != record_id:
                    history_record = {
                        "Date & Time": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "File Name": uploaded_file.name,
                        "Model": model_choice,
                        "Predicted Disease": label,
                        "Confidence": f"{confidence:.2f}%"}
                    st.session_state["prediction_history"].append(history_record)
                    st.session_state["last_prediction_id"] = record_id
            except Exception as e:
                st.error("Prediction failed.")
                st.exception(e)
    else:
        st.info(
            "🌿 Upload a rice leaf image to automatically "
            "see the image preview and prediction result.")
    st.divider()

    # DISEASE CLASSES
    st.subheader("🌱 Available Disease Classes")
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
            background:#E7F1E8;
            padding:15px;
            border-radius:12px;
            text-align:center;
            margin-top:25px;
        ">
            <p style="color:#245B38; margin:0; font-size:13px;">
                🌿 RiceGuard | Disease Classification
            </p>
        </div>
    """, unsafe_allow_html=True)
