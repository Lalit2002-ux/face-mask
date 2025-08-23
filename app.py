import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image
import requests
from io import BytesIO

# LOAD MODEL
MODEL_PATH = "model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# PAGE CONFIG
st.set_page_config(page_title="Mask Detection", page_icon="😷", layout="centered")

# CSS: Smooth Fade-in Animation
# CSS: Smooth Fade-in Animation + Animated Warning
st.markdown("""
    <style>
    /* Smooth fade-in effect */
    @keyframes fadeIn {
        0% { opacity: 0; transform: translateY(20px); }
        100% { opacity: 1; transform: translateY(0); }
    }

    /* Gradient background animation */
    @keyframes gradientMove {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    .stApp {
        background: linear-gradient(to right, #add8e6, #000428, #004e92);
        background-size: cover;
        color: white;
        animation: fadeIn 1.2s ease-in-out;
    }
    h1, h2, h3, h4, h5, h6, label, .stMarkdown, .stText {
        color: white !important;
    }
    .stAlert {
        background-color: rgba(0, 0, 0, 0.7) !important; 
        color: white !important;
        border: 1px solid #004e92 !important;
        border-radius: 10px;
        font-weight: bold;
        font-size: 18px;
        animation: fadeIn 1.5s ease-in-out;
    }

    /* Custom warning with animated gradient */
    .custom-warning {
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        font-size: 18px;
        font-weight: bold;
        color: white;
        background: linear-gradient(90deg, #ff6600, #ffcc00, #ff6600);
        background-size: 200% 200%;
        animation: gradientMove 4s ease infinite, fadeIn 2s ease-in-out;
        box-shadow: 0 0 15px rgba(255, 165, 0, 0.8);
    }

    .footer {
        width: 100%;
        background-color: rgba(0,0,0,0.7);
        color: white;
        text-align: center;
        padding: 10px;
        font-size: 14px;
        border-top: 1px solid #444;
        margin-top: 30px;
        animation: fadeIn 2.5s ease-in-out;
    }
    </style>
""", unsafe_allow_html=True)


# TITLE
st.title("Face Mask Detection App")
st.write("Upload an image OR paste a direct image URL to check if a person is wearing a mask.")

# Warning Box
st.markdown("""
    <div class="custom-warning">
        📸 Please upload a <b>clear and close-up face photo</b> for the best results.
    </div>
""", unsafe_allow_html=True)

# IMAGE INPUT
uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png", "webp"])
img_url = st.text_input("Or paste an image URL:")

img = None
if uploaded_file is not None:
    img = Image.open(uploaded_file)
elif img_url.strip():
    try:
        response = requests.get(img_url.strip())
        response.raise_for_status()
        img = Image.open(BytesIO(response.content))
    except Exception as e:
        st.error(f"❌ Could not load image from URL: {e}")

# Prediction Function
def predict_mask(img):
    img = np.array(img.convert("RGB"))
    img_resized = cv2.resize(img, (128, 128))
    img_rescaled = img_resized / 255.0
    img_reshaped = np.reshape(img_rescaled, [1, 128, 128, 3])
    result = model.predict(img_reshaped)
    return "✅ The person is WEARING a mask." if np.argmax(result) == 1 else "❌ The person is NOT WEARING a mask."

# Show Prediction
if img is not None:
    st.image(img, caption="Input Image", use_container_width=True)
    st.subheader("Prediction:")
    st.success(predict_mask(img))
else:
    st.info("Please upload an image or paste a valid image URL.")

# Footer
st.markdown("""
    <div class="footer">
        Made with ❤️ using <b>Streamlit</b> | Developed by <b>L@lit Singh</b> | 2025 
    </div>
""", unsafe_allow_html=True)
