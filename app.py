import streamlit as st
import numpy as np
from PIL import Image
import json
import os
import tensorflow as tf

st.set_page_config(
    page_title="Smart Agricultural Robot",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 AI-Based Smart Agricultural Robot")
st.subheader("Plant Disease Detection, Diagnosis and Smart Farming")

st.write("---")

# Load trained AI model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "models/plant_disease_model.keras"
    )

    with open("models/class_names.json", "r") as f:
        class_names = json.load(f)

    return model, class_names


# 1. Plant Disease Detection
st.header("1. Plant Disease Detection")

uploaded_file = st.file_uploader(
    "Upload a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Plant Leaf",
        width=300
    )

    model_path = "models/plant_disease_model.keras"
    class_path = "models/class_names.json"

    if os.path.exists(model_path) and os.path.exists(class_path):

        try:
            model, class_names = load_model()

            resized_image = image.resize((224, 224))

            image_array = np.array(resized_image)

            image_array = np.expand_dims(
                image_array, axis=0
            )

            prediction = model.predict(
                image_array,
                verbose=0
            )

            predicted_index = int(np.argmax(prediction))

            result = class_names[predicted_index]

            confidence = float(
                np.max(prediction) * 100
            )

            st.success(
                f"Predicted Disease: {result}"
            )

            st.info(
                f"Prediction Confidence: {confidence:.2f}%"
            )

            st.caption(
                "This is an experimental AI prediction. "
                "Please verify the result before taking action."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")

    else:
        st.warning("Trained AI model not found.")

st.write("---")


# 2. Disease Diagnosis
st.header("2. Disease Diagnosis")

disease = st.selectbox(
    "Select a disease for diagnosis",
    [
        "Select Disease",
        "Leaf Spot",
        "Powdery Mildew",
        "Early Blight",
        "Healthy Leaf"
    ]
)

diagnosis = {
    "Leaf Spot": "Dark spots may appear on leaves. Remove infected leaves and monitor the plant.",

    "Powdery Mildew": "White powder-like patches may appear. Improve air circulation.",

    "Early Blight": "Brown spots may appear on older leaves. Remove affected leaves.",

    "Healthy Leaf": "The selected plant appears healthy."
}

if disease != "Select Disease":
    st.info(diagnosis[disease])

st.write("---")


# 3. Mobile Robot Control
st.header("3. Mobile Robot Control")

st.write("Control the robot using the buttons below.")

if "robot_status" not in st.session_state:
    st.session_state.robot_status = "Stopped"

col1, col2, col3 = st.columns(3)

with col2:
    if st.button("⬆ Forward"):
        st.session_state.robot_status = "Moving Forward"

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("⬅ Left"):
        st.session_state.robot_status = "Moving Left"

with col2:
    if st.button("⏹ Stop"):
        st.session_state.robot_status = "Stopped"

with col3:
    if st.button("➡ Right"):
        st.session_state.robot_status = "Moving Right"

if st.button("⬇ Backward"):
    st.session_state.robot_status = "Moving Backward"

st.success(
    f"Robot Status: {st.session_state.robot_status}"
)

st.caption(
    "Note: These are simulated controls. "
    "No physical robot is connected."
)

st.write("---")


# 4. Soil Monitoring
st.header("4. Soil Monitoring")

col1, col2, col3 = st.columns(3)

with col1:
    moisture = st.slider(
        "Soil Moisture (%)", 0, 100, 65
    )

with col2:
    temperature = st.slider(
        "Temperature (°C)", 0, 50, 28
    )

with col3:
    humidity = st.slider(
        "Humidity (%)", 0, 100, 60
    )

st.write("### Soil Monitoring Results")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Soil Moisture", f"{moisture}%")

with col2:
    st.metric("Temperature", f"{temperature} °C")

with col3:
    st.metric("Humidity", f"{humidity}%")

st.caption(
    "Note: These are simulated sensor readings."
)

st.write("---")


# 5. Smart Spraying
st.header("5. Smart Spraying System")

spraying = st.toggle(
    "Activate Spraying System"
)

if spraying:
    st.success("Spraying System: ON")
else:
    st.warning("Spraying System: OFF")

st.caption(
    "Note: This is a software simulation, "
    "not physical spraying."
)

st.write("---")

st.info("Agricultural Robot Software Demonstration")

st.write(
    "Department of Electronics and Communication Engineering"
)