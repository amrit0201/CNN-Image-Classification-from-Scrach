import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load the trained model
model = tf.keras.models.load_model("trained_model.h5")

# Define class labels (as ordered in training generator)
CLASS_NAMES = ["Cat","Dog", "Snake"]

# Image preprocessing function
def preprocess_image(image: Image.Image):
    img = image.resize((224, 224))  # Resize to match model input
    img_array = np.array(img) / 255.0  # Normalize (0–1)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array

# Streamlit App
st.set_page_config(page_title="Animal Classifier", layout="centered")

st.title("Dog, Cat, Snake Classifier")
st.write("Upload an image, and the model will predict whether it's a **Dog, Cat, or Snake**.")

# File uploader
uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Load and display image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess and predict
    img_array = preprocess_image(image)
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions[0])
    confidence = np.max(predictions[0])

    # Show result
    st.markdown(f"### Prediction: **{CLASS_NAMES[predicted_class]}** ")
    st.write(f"Confidence: **{confidence:.2f}**")

    # Show probability distribution
    st.bar_chart(
        {CLASS_NAMES[i]: float(predictions[0][i]) for i in range(len(CLASS_NAMES))}
    )
