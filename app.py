import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Constants
IMG_SIZE = (128, 128)
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# Page config
st.set_page_config(page_title="Smart Garbage Classification", layout="wide")


# Load trained model
@st.cache_resource
def load_garbage_model():
    try:
        model = load_model("garbage_classifier.h5")
        return model
    except Exception as e:
        st.error(f"⚠️ Failed to load model: {e}")
        return None

model = load_garbage_model()

# --- Page Title ---
st.markdown(
    """
    <h1 style="text-align: center; color: #2E8B57;">
        ♻️ Smart Garbage Classification
    </h1>
    <p style="text-align: center; font-size:18px; color: gray;">
        Upload an image of waste material and let AI classify it for recycling!
    </p>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar ---
st.sidebar.header("Upload an Image")
uploaded_file = st.sidebar.file_uploader("Choose a file...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model is not None:
    # Layout: image left, results right
    col1, col2 = st.columns([1, 2])

    with col1:
        st.image(uploaded_file, caption='Uploaded Image', use_column_width=True)

    # Process image
    img = load_img(uploaded_file, target_size=IMG_SIZE)
    x = img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)

    # Predict
    pred = model.predict(x)
    pred_class = np.argmax(pred)
    confidence = np.max(pred)

    with col2:
        st.success(f"### 🔍 Prediction: **{CLASS_NAMES[pred_class]}**")
        st.metric(label="Confidence", value=f"{confidence * 100:.2f}%")

        # Confidence for all classes
        st.subheader("Class Probabilities")
        # Create a labeled DataFrame
        probs_df = pd.DataFrame({
        "Class": CLASS_NAMES,
        "Probability": pred[0]
        })

        # Set class names as index (x-axis labels)
        probs_df = probs_df.set_index("Class")

        st.bar_chart(probs_df)


else:
    st.info("⬅️ Please upload an image from the sidebar to start.")
