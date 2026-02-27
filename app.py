import streamlit as st
import numpy as np
import json
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import plotly.express as px
import plotly.graph_objects as go
import os

# =====================================
# PAGE CONFIG
# =====================================
st.set_page_config(
    page_title="UrbanGreen AI",
    page_icon="🌿",
    layout="wide"
)

# =====================================
# SAFE PATH HANDLING ✅ (DEPLOYMENT SAFE)
# =====================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model", "plant_disease_detector.h5")
CLASS_PATH = os.path.join(BASE_DIR, "model", "class_names.json")
REC_PATH = os.path.join(BASE_DIR, "model", "disease_recommendations.json")

# =====================================
# LOAD MODEL
# =====================================
model = load_model(MODEL_PATH)

with open(CLASS_PATH) as f:
    CLASS_NAMES = list(json.load(f).keys())

with open(REC_PATH) as f:
    RECOMMENDATIONS = json.load(f)

# =====================================
# SIDEBAR
# =====================================
st.sidebar.title("🌱 UrbanGreen AI")
st.sidebar.markdown("""
AI Powered Indoor Plant Monitoring

✅ Disease Detection  
✅ Smart Recommendations  
✅ Preventive Guidance  
""")

st.sidebar.info("Upload plant leaf image to analyze health.")

# =====================================
# HEADER
# =====================================
st.title("🌿 Indoor Plant Health Analysis Dashboard")
st.markdown("---")

col1, col2 = st.columns([1,1])

# =====================================
# IMAGE UPLOAD
# =====================================
with col1:
    uploaded_file = st.file_uploader(
        "Upload Plant Leaf Image",
        type=["jpg","jpeg","png"]
    )

# =====================================
# PREDICTION
# =====================================
if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    with col1:
        st.image(image, caption="Uploaded Plant", use_container_width=True)

    img = image.resize((224,224))
    arr = img_to_array(img)/255.0
    arr = np.expand_dims(arr,0)

    prediction = model.predict(arr)[0]

    class_index = np.argmax(prediction)
    disease = CLASS_NAMES[class_index]
    confidence = float(np.max(prediction))*100

    recommendation = RECOMMENDATIONS.get(
        disease,
        {
            "care":["General care required"],
            "nutrients":["Balanced fertilizer"],
            "prevention":["Maintain hygiene"]
        }
    )

    # =====================================
    # RESULT PANEL
    # =====================================
    with col2:

        st.subheader("🧠 Prediction Result")
        st.success(f"Detected Disease: **{disease}**")

        # Gauge Chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence,
            title={'text': "Prediction Confidence"},
            gauge={'axis': {'range': [0,100]}}
        ))

        st.plotly_chart(fig, use_container_width=True)

        # Probability Chart
        st.subheader("📊 Disease Probability")

        fig2 = px.bar(
            x=prediction,
            y=CLASS_NAMES,
            orientation="h",
            title="Model Prediction Distribution"
        )

        st.plotly_chart(fig2, use_container_width=True)

    # =====================================
    # RECOMMENDATIONS
    # =====================================
    st.markdown("---")
    st.header("🌿 Plant Care Recommendations")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("🩺 Care")
        for item in recommendation["care"]:
            st.write("✅", item)

    with c2:
        st.subheader("🌱 Nutrients")
        for item in recommendation["nutrients"]:
            st.write("🌿", item)

    with c3:
        st.subheader("🛡 Prevention")
        for item in recommendation["prevention"]:
            st.write("✔", item)

else:
    st.info("Upload an image to start plant health analysis.")