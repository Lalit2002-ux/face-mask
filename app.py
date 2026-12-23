from io import BytesIO
from pathlib import Path

import av
import numpy as np
import requests
import streamlit as st
import tensorflow as tf
from PIL import Image
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from mask_detection import MASK_CLASS, LiveMaskDetector, classify_masks

st.set_page_config(page_title="Mask Detection", page_icon="😷", layout="centered")

MODEL_PATH = Path(__file__).with_name("model.h5")


@st.cache_resource
def load_mask_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


@st.cache_resource
def load_face_detector():
    return LiveMaskDetector()


def show_live_camera():
    st.caption("Click Start and allow camera access to see a mask label on each face.")
    model = load_mask_model()
    detector = load_face_detector()

    def process_frame(frame):
        image = frame.to_ndarray(format="bgr24")
        annotated = detector.annotate(image, model)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    webrtc_streamer(
        key="live-mask-camera",
        mode=WebRtcMode.SENDRECV,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {"ideal": 15, "max": 20},
            },
            "audio": False,
        },
        video_frame_callback=process_frame,
        async_processing=True,
    )


def show_image_prediction():
    st.markdown("""
        <div class="custom-warning">
            📸 Please upload a <b>clear and close-up face photo</b> for the best results.
        </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
    image_url = st.text_input("Or paste a direct image URL").strip()
    if uploaded_file is None and not image_url:
        return

    try:
        if uploaded_file is not None:
            source = uploaded_file
        else:
            response = requests.get(image_url, timeout=10)
            response.raise_for_status()
            source = BytesIO(response.content)

        with Image.open(source) as image:
            rgb_image = image.convert("RGB")
    except requests.RequestException as error:
        st.error(f"Could not load the image URL. {error}")
        return
    except (OSError, Image.DecompressionBombError):
        st.error("Could not read the image. Try a valid JPG, PNG or WebP file.")
        return

    prediction = classify_masks(load_mask_model(), [np.asarray(rgb_image)])[0]
    st.image(rgb_image, caption="Input image", width="stretch")
    if prediction == MASK_CLASS:
        st.success("The person is wearing a mask.")
    else:
        st.warning("The person is not wearing a mask.")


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


st.title("Face Mask Detection App")
input_mode = st.radio("Input source", ("Live camera", "Image"), horizontal=True)
if input_mode == "Live camera":
    show_live_camera()
else:
    show_image_prediction()

# Footer
st.markdown("""
    <div class="footer">
        Made with ❤️ using <b>Streamlit</b> | Developed by <b>L@lit Singh</b> | 2025 
    </div>
""", unsafe_allow_html=True)
