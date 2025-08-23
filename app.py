import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image
import os


# LOAD MODEL
MODEL_PATH = "model.h5"  # Your trained model path
model = tf.keras.models.load_model(MODEL_PATH)

# STREAMLIT PAGE CONFIG
st.set_page_config(page_title="Mask Detection", page_icon="😷", layout="centered")

# CUSTOM BACKGROUND & STYLING
st.markdown("""
    <style>
    /* Gradient background */
    .stApp {
        background: linear-gradient(to right, #add8e6, #000428, #004e92); /* Light Blue → Dark Mix */
        background-size: cover;
        color: white;
    }

    /* Make all text white */
    h1, h2, h3, h4, h5, h6, label, .stMarkdown, .stText {
        color: white !important;
    }

    /* Darker prediction box */
    .stAlert {
        background-color: rgba(0, 0, 0, 0.7) !important; 
        color: white !important;
        border: 1px solid #004e92 !important;
        border-radius: 10px;
        font-weight: bold;
        font-size: 18px;
    }

    /* Footer Styling - Not Fixed Anymore */
    .footer {
        width: 100%;
        background-color: rgba(0,0,0,0.7);
        color: white;
        text-align: center;
        padding: 10px;
        font-size: 14px;
        border-top: 1px solid #444;
        margin-top: 30px;
    }
    </style>
""", unsafe_allow_html=True)

# TITLE
st.title("Face Mask Detection App")
#st.warning("📸 Please upload a **clear and close-up face photo** for the best results.")
st.write("Upload an image OR enter its path to check if a person is wearing a mask.")
# 🔥 Animated Warning Message
st.markdown("""
    <style>
    @keyframes pulse {
        0% { background-color: #ffcc00; }
        50% { background-color: #ff6600; }
        100% { background-color: #ffcc00; }
    }
    .custom-warning {
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        font-size: 18px;
        font-weight: bold;
        color: white;
        animation: pulse 2s infinite;
        box-shadow: 0 0 15px rgba(255, 165, 0, 0.8);
    }
    </style>
    <div class="custom-warning">
        📸 Please upload a <b>clear and close-up face photo</b> for the best results.
    </div>
""", unsafe_allow_html=True)

# IMAGE INPUT
uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png","webp"])
img_path_input = st.text_input("Or enter full image path (use forward slashes):")

img = None
if uploaded_file is not None:
    img = Image.open(uploaded_file)
elif img_path_input.strip():
    path = img_path_input.strip()
    path = os.path.normpath(path)
    if os.path.exists(path):
        img = Image.open(path)
    else:
        st.error("❌ File not found! Please check your path.")

# PREDICTION FUNCTION
def predict_mask(img):
    img = np.array(img.convert("RGB"))
    img_resized = cv2.resize(img, (128, 128))
    img_rescaled = img_resized / 255.0
    img_reshaped = np.reshape(img_rescaled, [1, 128, 128, 3])
    result = model.predict(img_reshaped)
    result_label = np.argmax(result)
    if result_label == 1:
        return "✅ The person in the image is WEARING a mask."
    else:
        return "❌ The person in the image is NOT WEARING a mask."

# RUN PREDICTION
if img is not None:
    st.image(img, caption="Uploaded Image", use_container_width=True)
    st.subheader("Prediction:")
    st.success(predict_mask(img))
else:
    st.info("Please upload an image or enter a valid image path.")

# FOOTER (Now Scrolls with Page)
st.markdown("""
    <div class="footer">
        Made with ❤️ using <b>Streamlit</b> | Developed by <b>L@lit Singh</b>
    </div>
""", unsafe_allow_html=True)
