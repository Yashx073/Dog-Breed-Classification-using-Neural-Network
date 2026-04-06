"""Streamlit app for Dog Breed Classification.

Run with:
    prime-run .tf-venv/bin/streamlit run app.py

Make sure you've trained and saved the model first by running:
    prime-run .tf-venv/bin/python main.py
"""

import os
from typing import Tuple

import numpy as np
import streamlit as st
import tensorflow as tf
import tensorflow_hub as hub
from PIL import Image

# Suppress TensorFlow and TensorFlow Hub logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.get_logger().setLevel("ERROR")


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "dog_breed_model.keras")
BREEDS_PATH = os.path.join(BASE_DIR, "dog_breeds.npy")
IMG_SIZE = 224


@st.cache_resource(show_spinner=True)
def load_model_and_labels() -> Tuple[tf.keras.Model, np.ndarray]:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Train and save the model by running main.py first."
        )
    if not os.path.exists(BREEDS_PATH):
        raise FileNotFoundError(
            f"Breed label file not found at {BREEDS_PATH}. Train and save the model by running main.py first."
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"KerasLayer": hub.KerasLayer},
    )
    breeds = np.load(BREEDS_PATH, allow_pickle=True)
    return model, breeds


def preprocess_image(image: Image.Image) -> tf.Tensor:
    image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(image).astype("float32") / 255.0
    return tf.expand_dims(img_array, axis=0)  # shape (1, H, W, 3)


def main() -> None:
    # Page configuration
    st.set_page_config(
        page_title="Dog Breed Classifier",
        page_icon="🐶",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    # Enhanced custom CSS styling
    st.markdown(
        """
        <style>
        * {
            margin: 0;
            padding: 0;
        }

        body {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }

        .main {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            min-height: 100vh;
            padding-top: 2rem !important;
        }

        /* Header Styling */
        .header-container {
            text-align: center;
            margin-bottom: 3rem;
            animation: fadeIn 0.8s ease-in;
        }

        .header-title {
            font-size: 3.5rem;
            font-weight: 800;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 0.5rem;
            animation: slideDown 0.8s ease-out;
        }

        .header-subtitle {
            font-size: 1.25rem;
            color: #555;
            font-weight: 500;
            animation: fadeIn 1s ease-in;
        }

        /* Upload Container */
        .upload-container {
            background: white;
            border-radius: 20px;
            padding: 2rem;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.1);
            margin-bottom: 2rem;
            border: 2px dashed #667eea;
            transition: all 0.3s ease;
        }

        .upload-container:hover {
            border-color: #764ba2;
            box-shadow: 0 15px 50px rgba(102, 126, 234, 0.2);
        }

        /* Image Container */
        .image-card {
            background: white;
            border-radius: 15px;
            padding: 1.5rem;
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.08);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }

        .image-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 12px 35px rgba(0, 0, 0, 0.15);
        }

        /* Button Styling */
        .stButton > button {
            width: 100%;
            padding: 0.75rem 1.5rem;
            font-size: 1.1rem;
            font-weight: 600;
            border: none;
            border-radius: 10px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        }

        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 25px rgba(102, 126, 234, 0.6);
        }

        .stButton > button:active {
            transform: translateY(0);
        }

        /* Prediction Cards */
        .prediction-container {
            background: white;
            border-radius: 15px;
            padding: 2rem;
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.08);
            margin-top: 2rem;
        }

        .predictions-title {
            font-size: 2rem;
            font-weight: 700;
            color: #333;
            margin-bottom: 1.5rem;
            text-align: center;
        }

        .prediction-card {
            background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
            border-radius: 12px;
            padding: 1.5rem;
            margin: 1rem 0;
            border-left: 5px solid;
            border-image: linear-gradient(135deg, #667eea 0%, #764ba2 100%) 1;
            transition: all 0.3s ease;
            position: relative;
            overflow: hidden;
        }

        .prediction-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: -100%;
            width: 100%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
            transition: left 0.5s;
        }

        .prediction-card:hover::before {
            left: 100%;
        }

        .prediction-card:hover {
            transform: translateX(5px);
            box-shadow: 0 8px 20px rgba(102, 126, 234, 0.2);
        }

        .rank-badge {
            display: inline-block;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 0.3rem 0.8rem;
            border-radius: 20px;
            font-weight: 700;
            font-size: 0.85rem;
            margin-right: 0.5rem;
        }

        .breed-name {
            font-size: 1.4rem;
            font-weight: 700;
            color: #333;
            margin-bottom: 0.5rem;
        }

        .breed-score {
            font-size: 0.95rem;
            color: #666;
            font-weight: 500;
        }

        /* Image Details */
        .details-box {
            background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
            border-radius: 12px;
            padding: 1.5rem;
            border-left: 4px solid #667eea;
        }

        .details-title {
            font-size: 1.1rem;
            font-weight: 700;
            color: #333;
            margin-bottom: 1rem;
        }

        .details-item {
            font-size: 0.95rem;
            color: #555;
            margin: 0.5rem 0;
        }

        /* Progress Bar Enhancement */
        .stProgress > div > div > div {
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        }

        /* Animations */
        @keyframes fadeIn {
            from { opacity: 0; }
            to { opacity: 1; }
        }

        @keyframes slideDown {
            from { 
                opacity: 0;
                transform: translateY(-20px);
            }
            to { 
                opacity: 1;
                transform: translateY(0);
            }
        }

        /* File uploader styling */
        .uploadedFile {
            border-radius: 10px;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Header
    st.markdown(
        "<div class='header-container'><div class='header-title'>🐶 Dog Breed Classifier</div><div class='header-subtitle'>Identify your dog's breed with AI-powered precision</div></div>",
        unsafe_allow_html=True,
    )

    model = None
    breeds = None
    load_error = None
    try:
        model, breeds = load_model_and_labels()
    except Exception as e:  # noqa: BLE001
        load_error = str(e)

    if load_error:
        st.error(load_error)
        st.stop()

    # Upload section
    st.markdown(
        "<p style='text-align: center; font-size: 1.1rem; color: #333; margin-bottom: 1.5rem; margin-top: 1rem;'><strong>Upload a Dog Image</strong></p>",
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Choose an image (JPG, JPEG, or PNG)", 
        type=["jpg", "jpeg", "png"], 
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        col1, col2 = st.columns([1.3, 1])

        with col1:
            st.markdown("<div class='image-card'>", unsafe_allow_html=True)
            image = Image.open(uploaded_file)
            st.image(image, caption="📸 Your uploaded image", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col2:
            st.markdown("<div class='details-box'>", unsafe_allow_html=True)
            st.markdown("<div class='details-title'>📋 Image Information</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='details-item'><strong>Resolution:</strong> {image.size[0]} × {image.size[1]} px</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='details-item'><strong>Format:</strong> {image.format or 'Unknown'}</div>", unsafe_allow_html=True)
            st.markdown("<div class='details-item'><strong>Mode:</strong> RGB</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        col_left, col_center, col_right = st.columns([1, 2, 1])
        
        with col_center:
            if st.button("✨ Analyze Breed Now ✨", use_container_width=True):
                with st.spinner("🔍 Analyzing your image..."):
                    input_tensor = preprocess_image(image)
                    preds = model.predict(input_tensor, verbose=0)[0]  # shape (num_classes,)

                    # Top 5 predictions
                    top_k = 5
                    top_indices = preds.argsort()[::-1][:top_k]
                    top_breeds = breeds[top_indices]
                    top_scores = preds[top_indices]

                st.markdown("<div class='prediction-container'>", unsafe_allow_html=True)
                st.markdown("<div class='predictions-title'>🎯 Top Breed Predictions</div>", unsafe_allow_html=True)

                for i, (breed, score) in enumerate(zip(top_breeds, top_scores), 1):
                    col_pred_name, col_pred_score = st.columns([2, 1])
                    
                    with col_pred_name:
                        st.markdown(
                            f"<div class='prediction-card'><div><span class='rank-badge'>#{i}</span><span class='breed-name'>{breed}</span></div><div class='breed-score'>Confidence: <strong>{score*100:.1f}%</strong></div></div>",
                            unsafe_allow_html=True,
                        )
                    
                    with col_pred_score:
                        st.progress(float(score), text=f"{score*100:.0f}%")
                
                st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown("")
        st.markdown("")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown(
                """
                <div style='text-align: center; padding: 2rem; background: white; border-radius: 15px; box-shadow: 0 8px 25px rgba(0, 0, 0, 0.08);'>
                <p style='font-size: 3rem; margin: 0;'>🐕</p>
                <p style='font-size: 1.3rem; color: #333; margin: 1rem 0; font-weight: 600;'>Ready to discover your dog's breed?</p>
                <p style='color: #666; margin: 0;'>Upload a clear image of a dog to get started</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
