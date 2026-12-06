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
    initial_sidebar_state="expanded")
apply_theme()

# ==========================================
# CONSTANTS
# ==========================================
CLASS_NAMES = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Leaf Blast"]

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
        compile=False)
    mobilenet = tf.keras.models.load_model(
        MOBILENET_MODEL_PATH,
        compile=False)
    return cnn, mobilenet

# ==========================================
# IMAGE PREPROCESSING
# ==========================================
def prepare_image(image, model_name):
    image = image.convert("RGB")
    image = image.resize((224, 224))
    image_array = np.array(
        image,
        dtype=np.float32)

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
        model_name)
    prediction = model.predict(
        processed,
        verbose=0)[0]

    predicted_index = int(np.argmax(prediction))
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
        class_names=CLASS_NAMES)

# ==========================================
# MODEL COMPARISON PAGE
# ==========================================
def comparison_page():
    st.markdown("""
        <div style="
            background: linear-gradient(120deg, #064E3B, #28764E);
            padding: 28px;
            border-radius: 18px;
            margin-bottom: 25px;
        ">
            <h1 style="color:white; margin:0;">
                📊 Model Performance Comparison
            </h1>
            <p style="color:#E1F0E3; margin-top:10px;">
                Comparative evaluation of CNN and MobileNetV2
                for rice leaf disease classification
            </p>
        </div>
    """, unsafe_allow_html=True)

    # MODEL OVERVIEW
    st.subheader("🏆 Model Performance Overview")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
            <div style="
                background:#E7F1E8;
                padding:20px;
                border-radius:15px;
                border-left:5px solid #28764E;
            ">
                <h3 style="color:#064E3B; margin:0;">CNN</h3>
                <p style="color:#245B38; margin:8px 0 0 0;">
                    Model trained from scratch
                </p>
                <h2 style="color:#064E3B; margin:10px 0 0 0;">
                    94.79%
                </h2>
                <p style="color:#245B38; margin:0;">
                    Accuracy
                </p>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div style="
                background:#E7F1E8;
                padding:20px;
                border-radius:15px;
                border-left:5px solid #064E3B;
            ">
                <h3 style="color:#064E3B; margin:0;">MobileNetV2</h3>
                <p style="color:#245B38; margin:8px 0 0 0;">
                    Transfer learning model
                </p>
                <h2 style="color:#064E3B; margin:10px 0 0 0;">
                    97.92%
                </h2>
                <p style="color:#245B38; margin:0;">
                    Accuracy
                </p>
            </div>
        """, unsafe_allow_html=True)
    st.divider()

    # PERFORMANCE METRICS
    st.subheader("📈 Detailed Performance Metrics")
    metrics_df = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Macro Precision",
            "Macro Recall",
            "Macro F1-Score",
            "Macro AUC (OvR)"
        ],
        "CNN": [94.79, 94.79, 94.79, 94.79, 98.96],
        "MobileNetV2": [97.92, 97.97, 97.92, 97.92, 99.88]})

    st.dataframe(
        metrics_df.style.format({
            "CNN": "{:.2f}%",
            "MobileNetV2": "{:.2f}%"
        }).highlight_max(
            axis=1,
            subset=["CNN", "MobileNetV2"],
            color="#C9F2D9"),
        use_container_width=True,
        hide_index=True)
    st.caption("Green highlights indicate the higher score for each metric.")
    st.divider()

    # ACCURACY COMPARISON
    st.subheader("📊 Accuracy Comparison")
    accuracy_df = pd.DataFrame({
        "Model": ["CNN", "MobileNetV2"],
        "Accuracy (%)": [94.79, 97.92]
    })
    st.bar_chart(
        accuracy_df.set_index("Model"),
        y="Accuracy (%)",
        color="#28764E")
    st.divider()

    # MODEL EFFICIENCY
    st.subheader("⚙️ Model Efficiency Comparison")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 🧠 CNN")
        st.metric("Training Time", "7.01 minutes")
        st.metric("Model Size", "4.88 MB")
    with col2:
        st.markdown("#### 🚀 MobileNetV2")
        st.metric("Training Time", "9.47 minutes")
        st.metric("Model Size", "9.20 MB")
    st.divider()

    # RESEARCH CONCLUSION
    st.subheader("📝 Research Conclusion")
    st.markdown("""
        <div style="
            background:#E7F1E8;
            padding:20px;
            border-radius:15px;
            border-left:5px solid #28764E;
        ">
            <h4 style="color:#064E3B; margin-top:0;">
                Key Findings
            </h4>
            <p style="color:#245B38;">
                MobileNetV2 achieved better classification performance
                than CNN, with an accuracy of 97.92% compared to 94.79%.
                It also achieved higher Macro Precision, Macro Recall,
                Macro F1-Score, and Macro AUC.
            </p>
            <p style="color:#245B38; margin-bottom:0;">
                However, CNN required less training time and had a
                smaller model size. This indicates a trade-off between
                classification performance and computational efficiency.
            </p>
        </div>
    """, unsafe_allow_html=True)

# ==========================================
# LOAD MODELS
# ==========================================
try:
    models = load_models()
    st.sidebar.success("Both models loaded successfully")
except Exception as e:
    st.error(
        "Unable to load models. "
        "Please check model files and dependencies.")
    st.exception(e)
    st.stop()

# PLACEHOLDER PAGES
def comparison_placeholder():
    st.info("Model Comparison feature is coming soon.")

def confusion_matrix_placeholder():
    st.title("🧩 Confusion Matrix")
    st.write("Comparison of classification results between CNN and MobileNetV2.")

    class_names = [
        "Bacterial Leaf Blight",
        "Brown Spot",
        "Leaf Blast"]

    # Confusion Matrix CNN
    cnn_matrix = pd.DataFrame(
        [[60, 0, 4],
         [0, 63, 1],
         [4, 1, 59]],
        index=class_names,
        columns=class_names)

    # Confusion Matrix MobileNetV2
    mobilenet_matrix = pd.DataFrame(
        [[63, 1, 0],
         [0, 64, 0],
         [3, 0, 61]],
        index=class_names,
        columns=class_names)

    # Pilihan model
    model_choice = st.selectbox(
        "Select Model",
        ["CNN", "MobileNetV2"])

    if model_choice == "CNN":
        matrix = cnn_matrix
        st.subheader("CNN Confusion Matrix")
    else:
        matrix = mobilenet_matrix
        st.subheader("MobileNetV2 Confusion Matrix")

    # Heatmap
    fig = px.imshow(
        matrix,
        text_auto=True,
        color_continuous_scale="Greens",
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Number of Images"
        }, aspect="auto")

    fig.update_layout(
        height=500,
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class",
        font=dict(size=12),
        coloraxis_colorbar=dict(
            title="Images"))

    fig.update_traces(textfont_size=16)

    st.plotly_chart(fig, use_container_width=True)
    st.caption("Rows represent actual classes, while columns represent predicted classes.")

def performance_placeholder():
    st.title("📊 Performance Metrics")
    st.write("Comprehensive performance evaluation of CNN and MobileNetV2 models.")

    # Performance metrics berdasarkan hasil penelitian
    metrics_data = {
        "Metric": [
            "Accuracy",
            "Macro Precision",
            "Macro Recall",
            "Macro F1-Score",
            "Macro AUC (OvR)"],
        "CNN": [
            94.79,
            94.79,
            94.79,
            94.79,
            98.96],
        "MobileNetV2": [
            97.92,
            97.97,
            97.92,
            97.92,
            99.88]}
    df = pd.DataFrame(metrics_data)

    # ==============================
    # KPI CARDS
    # ==============================
    st.subheader("📌 Key Performance Indicators")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "CNN Accuracy",
            "94.79%")
    with col2:
        st.metric(
            "MobileNetV2 Accuracy",
            "97.92%",
            delta="+3.13%")
    with col3:
        st.metric(
            "MobileNetV2 Macro F1",
            "97.92%",
            delta="+3.13%")
    col4, col5, col6 = st.columns(3)
    with col4:
        st.metric(
            "CNN Macro AUC",
            "98.96%")
    with col5:
        st.metric(
            "MobileNetV2 Macro AUC",
            "99.88%",
            delta="+0.92%")
    with col6:
        st.metric(
            "Test Images",
            "192")

    st.divider()

    # ==============================
    # PERFORMANCE COMPARISON CHART
    # ==============================
    st.subheader("📈 Model Performance Comparison")
    chart_data = df.melt(
        id_vars="Metric",
        value_vars=["CNN", "MobileNetV2"],
        var_name="Model",
        value_name="Score")

    fig = px.bar(
        chart_data,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text="Score",
        color_discrete_map={
            "CNN": "#8BC9A5",
            "MobileNetV2": "#064E3B"},
        labels={
            "Metric": "Evaluation Metrics",
            "Score": "Score (%)",
            "Model": "Model"})

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        textfont_size=11)

    fig.update_layout(
        height=500,
        yaxis=dict(
            title="Score (%)",
            range=[0, 110]),
        xaxis_title="Evaluation Metrics",
        legend_title="Model",
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(size=12),
        margin=dict(t=40, b=80))

    st.plotly_chart(
        fig,
        use_container_width=True)

    st.divider()

    # ==============================
    # DETAILED PERFORMANCE TABLE
    # ==============================
    st.subheader("📋 Detailed Performance Metrics")
    def highlight_best_performance(row):
        styles = [""] * len(row)
        if row["CNN"] > row["MobileNetV2"]:
            styles[row.index.get_loc("CNN")] = (
                "background-color: #D1FAE5; color: #064E3B; font-weight: bold")
        else:
            styles[row.index.get_loc("MobileNetV2")] = ("background-color: #D1FAE5; color: #064E3B; font-weight: bold")
        return styles
    
    styled_metrics = (
        df.style
        .format({
            "CNN": "{:.2f}%",
            "MobileNetV2": "{:.2f}%"})
        .apply(highlight_best_performance, axis=1)
        .set_properties(**{
            "text-align": "center",
            "padding": "12px"})
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#064E3B"),
                    ("color", "white"),
                    ("text-align", "center"),
                    ("padding", "12px")
                ]},
            {
                "selector": "td",
                "props": [("border", "1px solid #E5E7EB")]}]))
    
    st.dataframe(
        styled_metrics,
        use_container_width=True,
        hide_index=True)
    st.caption(
        "Green highlight indicates the model with the higher score "
        "for each evaluation metric.")
    st.divider()

    # ==============================
    # MODEL EFFICIENCY
    # ==============================
    st.subheader("⚙️ Model Efficiency Comparison")
    efficiency_data = pd.DataFrame({
        "Metric": [
            "Training Time (minutes)",
            "Model Size (MB)"],
        "CNN": [
            7.01,
            4.88],
        "MobileNetV2": [
            9.47,
            9.20]})

    efficiency_col1, efficiency_col2 = st.columns(2)
    with efficiency_col1:
        st.metric(
            "CNN Training Time",
            "7.01 minutes")
        st.metric(
            "CNN Model Size",
            "4.88 MB")

    with efficiency_col2:
        st.metric(
            "MobileNetV2 Training Time",
            "9.47 minutes")
        st.metric(
            "MobileNetV2 Model Size",
            "9.20 MB")

    st.dataframe(
        efficiency_data,
        use_container_width=True,
        hide_index=True)

    st.divider()

    # ==============================
    # AUTOMATIC CONCLUSION
    # ==============================
    st.subheader("💡 Performance Analysis")

    st.success(
        """
        **MobileNetV2 achieves better classification performance**
        than CNN from scratch.

        MobileNetV2 obtains 97.92% accuracy, compared to 94.79%
        for CNN. It also achieves higher Macro Precision,
        Macro Recall, Macro F1-Score, and Macro AUC.
        """)

    st.info(
        """
        **Efficiency trade-off:**

        CNN requires less training time (7.01 minutes)
        and has a smaller model size (4.88 MB).

        MobileNetV2 requires 9.47 minutes of training
        and has a model size of 9.20 MB.
        """)

    st.caption(
        "Evaluation results are based on 192 test images "
        "from the Rice Leaf Disease Dataset.")

def history_placeholder():
    st.title("🕒 Prediction History")
    st.write("View the history of rice leaf disease classifications.")

    history = st.session_state.get("prediction_history", [])
    if not history:
        st.info(
            "No prediction history yet. "
            "Classify a rice leaf image to get started.")
        return

    # SUMMARY
    total_predictions = len(history)
    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Total Predictions",
            total_predictions)
    with col2:
        unique_models = len(set(item["Model"] for item in history))
        st.metric(
            "Models Used",
            unique_models)
    st.divider()

    # HISTORY TABLE
    st.subheader("📋 Classification Records")
    history_df = pd.DataFrame(history)
    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True)

    # CLEAR HISTORY
    st.divider()
    if st.button(
        "🗑️ Clear History",
        type="secondary"):
        st.session_state["prediction_history"] = []
        st.session_state.pop("latest_prediction", None)
        st.success("Prediction history cleared.")
        st.rerun()

def about_page():
    from pages.about import show_about
    show_about()

# NAVIGATION
dashboard = st.Page(
    dashboard_page,
    title="Dashboard",
    icon="🌾",
    default=True)

classification = st.Page(
    classification_page,
    title="Classification",
    icon="🔍")

comparison = st.Page(
    comparison_page,
    title="Model Comparison",
    icon="📊")

confusion_matrix = st.Page(
    confusion_matrix_placeholder,
    title="Confusion Matrix",
    icon="🧩")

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
    icon="ℹ️")

pages = {
    "MAIN MENU": [dashboard, classification],
    "MODEL ANALYSIS": [comparison, confusion_matrix, performance],
    "PREDICTION": [history],
    "INFORMATION": [about]}
pg = st.navigation(pages)

# ==========================================
# SIDEBAR BRANDING
# ==========================================
with st.sidebar:
    st.divider()
    st.markdown("### 🌱 About RiceGuard")
    st.caption(
        "An intelligent system for rice leaf disease classification "
        "using Deep Learning.")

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
st.caption("🌿 RiceGuard | Rice Leaf Disease Classification | CNN vs MobileNetV2")
