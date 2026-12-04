
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

from PIL import Image
from pathlib import Path
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from components.sidebar import apply_theme


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RiceGuard | Rice Leaf Disease",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_theme()


# ==========================================
# CONSTANTS
# ==========================================

CLASS_NAMES = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Leaf Blast"
]

BASE_DIR = Path(__file__).resolve().parent

CNN_MODEL_PATH = BASE_DIR / "best_cnn_model.keras"
MOBILENET_MODEL_PATH = BASE_DIR / "MobileNetV2_Baseline_Best.keras"


# ==========================================
# LOAD MODELS
# ==========================================

@st.cache_resource
def load_models():

    cnn = tf.keras.models.load_model(
        CNN_MODEL_PATH,
        compile=False
    )

    mobilenet = tf.keras.models.load_model(
        MOBILENET_MODEL_PATH,
        compile=False
    )

    return cnn, mobilenet


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def prepare_image(image, model_name):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    if model_name == "CNN":
        image_array = image_array / 255.0

    else:
        image_array = preprocess_input(image_array)

    return np.expand_dims(image_array, axis=0)


# ==========================================
# PREDICTION
# ==========================================

def predict(image, model_name, models):

    model = models[0] if model_name == "CNN" else models[1]

    processed = prepare_image(
        image,
        model_name
    )

    prediction = model.predict(
        processed,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(prediction)
    )

    return CLASS_NAMES[predicted_index], prediction


# ==========================================
# DASHBOARD PAGE
# ==========================================

def dashboard_page():

    from pages.dashboard import show_dashboard

    show_dashboard()


# ==========================================
# CLASSIFICATION PAGE
# ==========================================

def classification_page():

    from pages.classification import show_classification

    show_classification()

    st.divider()

    st.subheader("⚙️ Classification Settings")

    model_choice = st.selectbox(
        "Select Deep Learning Model",
        ["CNN", "MobileNetV2"],
        key="classification_model"
    )

    uploaded_file = st.file_uploader(
        "Upload Rice Leaf Image",
        type=["jpg", "jpeg", "png"],
        key="classification_upload"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)

        st.divider()

        col1, col2 = st.columns([1, 1])

        with col1:

            st.image(
                image,
                caption="Uploaded Rice Leaf Image",
                use_container_width=True
            )

        with col2:

            st.markdown("### Prediction")

            if st.button(
                "🌿 Classify Image",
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

                    confidence = float(
                        np.max(probabilities)
                    ) * 100

                    st.success("Classification completed!")

                    st.markdown("### Prediction Result")

                    st.subheader(f"🌱 {label}")

                    st.metric(
                        "Confidence Score",
                        f"{confidence:.2f}%"
                    )

                    probability_df = pd.DataFrame({
                        "Disease": CLASS_NAMES,
                        "Probability (%)": probabilities * 100
                    })

                    st.markdown("### Class Probabilities")

                    st.bar_chart(
                        probability_df.set_index("Disease")
                    )

                except Exception as e:

                    st.error("Prediction failed.")
                    st.exception(e)


# ==========================================
# MODEL COMPARISON PAGE
# ==========================================

def comparison_page():

    st.title("📊 Model Performance Comparison")

    st.write(
        "Comparison between CNN trained from scratch "
        "and MobileNetV2 using transfer learning."
    )

    comparison = pd.DataFrame({

        "Metric": [
            "Accuracy",
            "Macro Precision",
            "Macro Recall",
            "Macro F1",
            "Macro AUC (OvR)",
            "Training Time (minutes)",
            "Model Size (MB)"
        ],

        "CNN": [
            94.79,
            94.79,
            94.79,
            94.79,
            98.96,
            7.01,
            4.88
        ],

        "MobileNetV2": [
            97.92,
            97.97,
            97.92,
            97.92,
            99.88,
            9.47,
            9.20
        ]
    })

    st.subheader("Performance Metrics")

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Accuracy Comparison")

    accuracy_df = pd.DataFrame({

        "Model": [
            "CNN",
            "MobileNetV2"
        ],

        "Accuracy (%)": [
            94.79,
            97.92
        ]
    })

    st.bar_chart(
        accuracy_df.set_index("Model")
    )

    st.divider()

    st.subheader("Research Conclusion")

    st.info(
        "MobileNetV2 achieved higher accuracy than CNN, "
        "while CNN required less training time and had "
        "a smaller model size."
    )


# ==========================================
# LOAD MODELS
# ==========================================

try:

    models = load_models()

    st.sidebar.success(
        "Both models loaded successfully"
    )

except Exception as e:

    st.error(
        "Unable to load models. "
        "Please check model files and dependencies."
    )

    st.exception(e)

    st.stop()


# ==========================================
# NAVIGATION
# ==========================================

dashboard = st.Page(
    dashboard_page,
    title="Dashboard",
    icon="🌾",
    default=True
)

classification = st.Page(
    classification_page,
    title="Classification",
    icon="🔍"
)

comparison = st.Page(
    comparison_page,
    title="Model Comparison",
    icon="📊"
)

pages = {
    "MAIN MENU": [
        dashboard,
        classification,
        comparison
    ]
}

pg = st.navigation(pages)


# ==========================================
# SIDEBAR BRANDING
# ==========================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 10px 0 18px 0;">
            <h1 style="
                color: white;
                font-size: 27px;
                margin-bottom: 0;
            ">
                🌾 RiceGuard
            </h1>
            <p style="
                color: #C6DFC9;
                font-size: 12px;
                margin-top: 4px;
            ">
                Rice Leaf Disease Classification
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()


# ==========================================
# RUN SELECTED PAGE
# ==========================================

pg.run()


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "🌿 RiceGuard | Rice Leaf Disease Classification | CNN vs MobileNetV2"
)
