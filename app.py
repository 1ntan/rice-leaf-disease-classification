import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import plotly.express as px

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

    show_classification(
        predict=predict,
        models=models,
        class_names=CLASS_NAMES
    )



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



# PLACEHOLDER PAGES

def comparison_placeholder():
    st.info("Model Comparison feature is coming soon.")

def confusion_matrix_placeholder():

    st.title("🧩 Confusion Matrix")
    st.write(
        "Comparison of classification results "
        "between CNN and MobileNetV2."
    )

    class_names = [
        "Bacterial Leaf Blight",
        "Brown Spot",
        "Leaf Blast"
    ]

    cnn_matrix = pd.DataFrame(
        [
            [60, 0, 4],
            [0, 63, 1],
            [4, 1, 59]
        ],
        index=class_names,
        columns=class_names
    )

    mobilenet_matrix = pd.DataFrame(
        [
            [63, 1, 0],
            [0, 64, 0],
            [3, 0, 61]
        ],
        index=class_names,
        columns=class_names
    )

   model_choice = st.selectbox(
        "Select Model",
        ["CNN", "MobileNetV2"]
    )
    
    if model_choice == "CNN":
        matrix = cnn_matrix
        st.subheader("CNN Confusion Matrix")
    else:
        matrix = mobilenet_matrix
        st.subheader("MobileNetV2 Confusion Matrix")
    
    fig = px.imshow(
        matrix,
        text_auto=True,
        color_continuous_scale="Greens",
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Number of Images"
        },
        aspect="auto"
    )
    
    fig.update_layout(
        height=500,
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class"
    )
    
    st.plotly_chart(
        fig,
        use_container_width=True
    )
    st.caption(
        "Rows represent actual classes, while columns "
        "represent predicted classes."
    )

def performance_placeholder():
    st.info("Performance Metrics feature is coming soon.")

def history_placeholder():
    st.info("Prediction History feature is coming soon.")

def about_page():
    from pages.about import show_about

    show_about()


# NAVIGATION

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

confusion_matrix = st.Page(
    confusion_matrix_placeholder,
    title="Confusion Matrix",
    icon="🧩"
)

performance = st.Page(
    performance_placeholder,
    title="Performance Metrics",
    icon="📈"
)

history = st.Page(
    history_placeholder,
    title="Prediction History",
    icon="🕘"
)

about = st.Page(
    about_page,
    title="About RiceGuard",
    icon="ℹ️"
)

pages = {
    "MAIN MENU": [dashboard, classification],
    "MODEL ANALYSIS": [comparison, confusion_matrix, performance],
    "PREDICTION": [history],
    "INFORMATION": [about]
}

pg = st.navigation(pages)


# ==========================================
# SIDEBAR BRANDING
# ==========================================

with st.sidebar:
    
    st.divider()

    st.markdown("### 🌱 About RiceGuard")
    st.caption(
        "An intelligent system for rice leaf disease classification "
        "using Deep Learning."
    )

    st.divider()

    st.markdown("**DISEASE CLASSES**")
    st.caption("🦠 Bacterial Leaf Blight")
    st.caption("🍂 Brown Spot")
    st.caption("🌿 Leaf Blast")

    st.divider()

    st.caption("RiceGuard v1.0")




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
