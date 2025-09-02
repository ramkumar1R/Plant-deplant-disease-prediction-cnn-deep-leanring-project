import os
import json
from PIL import Image
import base64

import numpy as np
import tensorflow as tf
import streamlit as st

# --- Configuration ---
# Set the title and icon for the Streamlit app page
st.set_page_config(
    page_title="Plant Disease Classifier",
    page_icon="🌿",
    layout="centered"
)

# --- Path Setup ---
# Get the absolute path of the directory containing this script
working_dir = os.path.dirname(os.path.abspath(__file__))
# Construct the full path to the model and class indices files
model_path = os.path.join(working_dir, 'trained_model', 'plant_disease_prediction_model.h5')
class_indices_path = os.path.join(working_dir, 'class_indices.json')
# Path to the local background image
background_image_path = os.path.join(working_dir, 'background.jpeg')

# --- Helper function for Base64 image encoding ---
def get_base64_image(image_path):
    """Encodes a local image file to a Base64 string."""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode()
    except FileNotFoundError:
        st.error(f"Background image not found at: {image_path}")
        return None
    except Exception as e:
        st.error(f"Error encoding background image: {e}")
        return None

# --- Load the Pre-trained Model and Class Names ---
@st.cache_resource
def load_model_and_classes():
    """Loads the TensorFlow model and class indices."""
    try:
        model = tf.keras.models.load_model(model_path)
        with open(class_indices_path, 'r') as f:
            class_indices = json.load(f)
        return model, class_indices
    except Exception as e:
        st.error(f"Error loading model or class indices: {e}")
        return None, None

model, class_indices = load_model_and_classes()
encoded_background = get_base64_image(background_image_path)

if model is None or class_indices is None or encoded_background is None:
    st.stop() # Stop the app if resources could not be loaded

# --- Functions for Prediction ---
def load_and_preprocess_image(image_file, target_size=(224, 224)):
    """Loads and preprocesses an image from a file object."""
    img = Image.open(image_file)
    img = img.resize(target_size)
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array.astype('float32') / 255.0
    return img_array

def predict_image_class(image_file, model, class_indices):
    """Predicts the class of an image."""
    preprocessed_img = load_and_preprocess_image(image_file)
    predictions = model.predict(preprocessed_img, verbose=0)
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    predicted_class_name = class_indices.get(str(predicted_class_index), "Unknown")
    return predicted_class_name

# --- Streamlit App UI and Logic ---
def create_app_ui(encoded_background):
    """Builds the Streamlit user interface."""
    background_url = f"data:image/jpeg;base64,{encoded_background}" if encoded_background else ""
    
    st.markdown(f"""
        <style>
        /* Set a background image for the entire app */
        .stApp {{
            background-image: url("{background_url}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}

        /* Style the main container (where the app content is) */
        .st-emotion-cache-1jmpsf6 {{
            background-color: rgba(0, 0, 0, 0.7);
            border-radius: 10px;
        }}
        
        /* Style the button */
        .stButton>button {{
            background-color: #4CAF50;
            color: white;
            padding: 10px 15px;
            border-radius: 5px;
            cursor: pointer;
            border: none;
            font-size: 16px;
        }}
        .stButton>button:hover {{
            background-color: #45a049;
        }}
        
        /* Change all text elements to a lighter color for better visibility on a dark background */
        /* These classes target headers, paragraphs, labels, and the upload text */
        .st-emotion-cache-19t501u, h1, h2, h3, h4, h5, h6, 
        .st-emotion-cache-1f19p5b, .st-emotion-cache-1c99r3d {{
             color: white;
        }}
        
        /* Ensure the prediction success message is also white and visible */
        .st-emotion-cache-12m1s6w p {{
            color: white !important;
        }}

        /* Change the color of all font elements to white */
        * {{
            color: white;
        }}
        </style>
    """, unsafe_allow_html=True)
    
    st.title('Plant Disease Classifier')
    st.markdown("""
        <div style="text-align: center; color: white;">
            <p>Upload an image of a plant leaf to get a disease prediction.</p>
        </div>
    """, unsafe_allow_html=True)

    uploaded_image = st.file_uploader(
        "Upload an image...",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
    )
    
    # Create two columns for layout
    col1, col2 = st.columns([1, 1])

    with col1:
        if uploaded_image is not None:
            # Display the uploaded image
            st.image(
                uploaded_image,
                caption="Original Image",
                use_column_width=True
            )
    
    with col2:
        if uploaded_image is not None:
            if st.button('Classify'):
                with st.spinner("Classifying..."):
                    # Get the prediction
                    prediction = predict_image_class(uploaded_image, model, class_indices)
                    st.success(f'Prediction: {prediction}')

# --- Main entry point of the script ---
if __name__ == '__main__':
    create_app_ui(encoded_background)
