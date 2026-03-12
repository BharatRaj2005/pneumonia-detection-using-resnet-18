import os
import sys
import logging
import time
import io
import shutil
import random
from pathlib import Path
import glob

# Configure minimal settings to reduce errors
os.environ["STREAMLIT_LOGGER_LEVEL"] = "error"

# Import core libraries
import streamlit as st
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import torch


def _create_demo_gradcam(image):
    image_rgb = np.array(image.convert("RGB"))
    height, width = image_rgb.shape[:2]
    center = (int(width * 0.62), int(height * 0.48))
    radius = max(18, min(height, width) // 6)

    heatmap = np.zeros((height, width), dtype=np.float32)
    cv2.circle(heatmap, center, radius, 1.0, -1)
    heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=18, sigmaY=18)
    heatmap = heatmap / max(float(heatmap.max()), 1e-8)

    overlay = overlay_gradcam(image_rgb, heatmap, alpha=0.45)
    highlighted = image_rgb.copy()
    cv2.circle(highlighted, center, radius, (255, 90, 90), 3)

    return {
        "heatmap": heatmap,
        "overlay": overlay,
        "highlighted_regions": highlighted,
    }

# Add the current directory to sys.path to resolve module imports
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "pneumonia_detection_app"))

# Import custom modules - wrap in try/except for demo mode
try:
    from pneumonia_detection_app.preprocessing.utils import preprocess_image, cv2_to_pil
    from pneumonia_detection_app.model.load_model import load_model
    from pneumonia_detection_app.inference import predict_image, generate_gradcam, overlay_gradcam
    DEMO_MODE = False
except Exception as e:
    DEMO_MODE = True
    print(f"Error importing modules: {e}. Running in demo mode.")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Paths
MODEL_PATH = "pneumonia_resnet18.pt"
SAMPLE_DIR = os.path.join(BASE_DIR, "assets", "sample_images")
DATASET_DIR = os.path.join(BASE_DIR, "Chest X-Ray Images(Pneumonia)", "chest_xray")

os.makedirs(SAMPLE_DIR, exist_ok=True)


def setup_sample_images(force_refresh=False):
    normal_path = os.path.join(SAMPLE_DIR, "normal.jpg")
    pneumonia_path = os.path.join(SAMPLE_DIR, "pneumonia.jpg")

    if not force_refresh and os.path.exists(normal_path) and os.path.exists(pneumonia_path):
        try:
            Image.open(normal_path).convert("RGB")
            Image.open(pneumonia_path).convert("RGB")
            return True
        except:
            pass

    root_normal = os.path.join(BASE_DIR, "normal.jpeg")
    root_pneumonia = os.path.join(BASE_DIR, "pneumonia.jpg")

    try:
        if os.path.exists(root_normal) and os.path.exists(root_pneumonia):
            shutil.copy(root_normal, normal_path)
            shutil.copy(root_pneumonia, pneumonia_path)
            return True
    except:
        pass

    if os.path.exists(DATASET_DIR):
        try:
            n_dir = os.path.join(DATASET_DIR, "train", "NORMAL")
            p_dir = os.path.join(DATASET_DIR, "train", "PNEUMONIA")
            shutil.copy(os.path.join(n_dir, os.listdir(n_dir)[0]), normal_path)
            shutil.copy(os.path.join(p_dir, os.listdir(p_dir)[0]), pneumonia_path)
            return True
        except:
            pass

    normal_img = Image.new("RGB", (224, 224), "white")
    pneumonia_img = Image.new("RGB", (224, 224), (245, 230, 230))
    normal_img.save(normal_path)
    pneumonia_img.save(pneumonia_path)
    return True


@st.cache_resource
def get_model():
    if DEMO_MODE:
        return "DEMO_MODEL", {"device": "cpu"}

    try:
        return load_model(MODEL_PATH)
    except Exception:
        logger.error("Model not found")
        return None, None


def main():
    st.set_page_config(
        page_title="Pneumonia Detection App",
        page_icon="🫁",
        layout="wide"
    )

    st.markdown("# 🫁 Pneumonia Detection from Chest X-rays")

    if DEMO_MODE:
        st.warning("Running in DEMO MODE (simulated predictions)")

    with st.spinner("Loading model..."):
        model, metadata = get_model()
        if model is None:
            st.error("Model failed to load")
            st.stop()

    setup_sample_images()

    with st.sidebar:
        st.header("Preprocessing Options")

        clahe = st.checkbox("CLAHE")
        histogram_eq = st.checkbox("Histogram Equalization")
        denoising = st.checkbox("Denoising")

        st.session_state.preprocessing_options = {
            "clahe": clahe,
            "histogram_eq": histogram_eq,
            "denoising": denoising
        }

        st.markdown("---")
        st.subheader("Sample Images")

        n_path = os.path.join(SAMPLE_DIR, "normal.jpg")
        p_path = os.path.join(SAMPLE_DIR, "pneumonia.jpg")

        if st.button("Load Normal Sample"):
            st.session_state.uploaded_image = Image.open(n_path).convert("RGB")
            st.rerun()

        if st.button("Load Pneumonia Sample"):
            st.session_state.uploaded_image = Image.open(p_path).convert("RGB")
            st.rerun()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Upload Chest X-ray")
        uploaded_file = st.file_uploader("Choose image", type=["jpg", "jpeg", "png"])

        if uploaded_file:
            st.session_state.uploaded_image = Image.open(uploaded_file).convert("RGB")

        if "uploaded_image" in st.session_state:
            st.image(
                st.session_state.uploaded_image,
                caption="Uploaded Chest X-ray"
            )
        else:
            st.info("Upload or select a sample image")

    process = st.button("Detect Pneumonia", type="primary")

    if process and "uploaded_image" in st.session_state:
        img = st.session_state.uploaded_image.copy()
        options = st.session_state.preprocessing_options
        gradcam_result = None

        if DEMO_MODE:
            processed = img
            prediction = random.choice(["Normal", "Pneumonia"])
            confidence = random.uniform(70, 95)
            if prediction == "Pneumonia":
                gradcam_result = _create_demo_gradcam(img)
        else:
            arr, _ = preprocess_image(img, options)
            processed = cv2_to_pil(arr)
            result = predict_image(model, processed, metadata["device"])
            prediction = result["prediction"]
            confidence = result["probability"]
            if prediction == "Pneumonia":
                gradcam_result = generate_gradcam(model, processed, metadata["device"])

        st.session_state.processed_image = processed
        st.session_state.prediction = prediction
        st.session_state.confidence = confidence
        if gradcam_result is not None:
            st.session_state.gradcam_overlay = gradcam_result["overlay"]
            st.session_state.gradcam_highlighted = gradcam_result["highlighted_regions"]
            st.session_state.gradcam_heatmap = gradcam_result["heatmap"]
        else:
            st.session_state.pop("gradcam_overlay", None)
            st.session_state.pop("gradcam_highlighted", None)
            st.session_state.pop("gradcam_heatmap", None)
        st.rerun()

    if "processed_image" in st.session_state:
        st.markdown("---")
        c1, c2 = st.columns(2)

        c1.image(
            st.session_state.uploaded_image,
            caption="Original Image"
        )

        c2.image(
            st.session_state.processed_image,
            caption="Processed Image"
        )

        if st.session_state.prediction == "Normal":
            st.success(f"Prediction: NORMAL ({st.session_state.confidence:.2f}%)")
        else:
            st.error(f"Prediction: PNEUMONIA ({st.session_state.confidence:.2f}%)")

        if st.session_state.prediction == "Pneumonia" and "gradcam_overlay" in st.session_state:
            st.subheader("Grad-CAM Visualization")
            st.warning("Red and yellow regions indicate the lung areas that most influenced the pneumonia prediction.")

            g1, g2 = st.columns(2)

            g1.image(
                st.session_state.gradcam_overlay,
                caption="Grad-CAM Overlay"
            )

            g2.image(
                st.session_state.gradcam_highlighted,
                caption="Highlighted High-Risk Regions"
            )


if __name__ == "__main__":
    main()