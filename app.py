import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

# Load the trained model
MODEL_PATH = "models/wheat_disease_model.h5"
model = load_model(MODEL_PATH)

# Define class labels as per training
class_names = ['Brown Rust', 'Healthy', 'Smut', 'Yellow Rust']

# Image preprocessing function
def preprocess_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize((224, 224))  # Match training size
    img_array = np.array(image) / 255.0  # Normalize
    return np.expand_dims(img_array, axis=0)

# Streamlit App UI
st.set_page_config(page_title="🌾 Wheat Disease Classifier", layout="centered")
st.title("🌾 Wheat Disease Detection App")
st.markdown("Upload a wheat plant image and detect if it's **healthy** or has a **disease**.")

# File uploader
uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="🖼 Uploaded Image", use_container_width=True)

    if st.button("🔍 Predict"):
        with st.spinner("🧠 Analyzing the image..."):
            processed_image = preprocess_image(image)
            prediction = model.predict(processed_image)[0]
            predicted_index = np.argmax(prediction)
            predicted_label = class_names[predicted_index]
            confidence = prediction[predicted_index] * 100

            if predicted_label == "Healthy":
                st.success(f"🟢 The plant is **Healthy** ({confidence:.2f}% confidence)")
            else:
                st.error(f"🔴 Disease Detected: **{predicted_label}** ({confidence:.2f}% confidence)")

        # Optional: Show all class probabilities
        with st.expander("🔎 View all class probabilities"):
            for i, prob in enumerate(prediction):
                st.write(f"{class_names[i]}: {prob * 100:.2f}%")
