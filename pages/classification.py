import streamlit as st
import numpy as np
import pandas as pd

from PIL import Image
from datetime import datetime

def show_classification(predict, models, class_names):
    # INITIALIZE PREDICTION HISTORY
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []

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

    # IMAGE UPLOADER
    st.subheader("📤 Upload Rice Leaf Image")

    uploaded_file = st.file_uploader(
        "Pilih gambar daun padi",
        type=["jpg", "jpeg", "png"],
        key="classification_upload",
        help="Format gambar: JPG, JPEG, PNG"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        # LEFT: IMAGE PREVIEW
        with col1:
            st.markdown("### 🖼️ Uploaded Image")

            st.image(
                image,
                caption="Rice Leaf Image",
                use_container_width=True
            )

            st.caption(f"File: {uploaded_file.name}")

        # RIGHT: PREDICTION
        with col2:
            st.markdown("### 🔬 Prediction Result")

            if st.button(
                "🔍 Classify Image",
                type="primary",
                use_container_width=True
            ):
                try:
                    with st.spinner("Analyzing rice leaf image..."):

                        label, probabilities = predict(
                            image,
                            model_choice,
                            models
                        )

                    probabilities = np.asarray(
                        probabilities
                    ).reshape(-1)

                    confidence = float(
                        np.max(probabilities)
                    ) * 100

                    prediction_time = datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )

                    # SAVE TO SESSION STATE
                    result = {
                        "filename": uploaded_file.name,
                        "model": model_choice,
                        "prediction": label,
                        "confidence": confidence,
                        "probabilities": probabilities.tolist(),
                        "time": prediction_time,
                        "file_size": uploaded_file.size
                    }

                    st.session_state["latest_prediction"] = result

                    st.session_state["prediction_history"].append({
                        "Date & Time": prediction_time,
                        "File Name": uploaded_file.name,
                        "Model": model_choice,
                        "Predicted Disease": label,
                        "Confidence": f"{confidence:.2f}%"
                    })

                    st.success("Classification completed!")

                except Exception as e:
                    st.error("Prediction failed.")
                    st.exception(e)

            # DISPLAY LATEST RESULT FOR THIS IMAGE AND MODEL
            result = st.session_state.get("latest_prediction")

            current_file_key = (
                uploaded_file.name,
                uploaded_file.size,
                model_choice
            )

            if result is not None:
                result_file_key = (
                    result["filename"],
                    result["file_size"],
                    result["model"]
                )

                if current_file_key == result_file_key:

                    st.success("Classification completed!")

                    st.markdown(
                        f"**Predicted Disease: {result['prediction']}**"
                    )

                    st.metric(
                        "Confidence Score",
                        f"{result['confidence']:.2f}%"
                    )

                    probability_df = pd.DataFrame({
                        "Disease": class_names,
                        "Probability (%)": [
                            value * 100
                            for value in result["probabilities"]
                        ]
                    })

                    st.markdown("#### Class Probabilities")

                    st.bar_chart(
                        probability_df.set_index("Disease")
                    )

    else:
        st.info(
            "🌿 Upload a rice leaf image to see the "
            "image preview and prediction result."
        )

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
