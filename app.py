import streamlit as st
from predict import predict_image
from PIL import Image
import tempfile

st.set_page_config(
    page_title="Deepfake Detector",
    layout="centered"
)

st.title("Deepfake Image Detection System")
st.subheader("Using CNN + Fuzzy Logic")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=['jpg', 'jpeg', 'png']
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption='Uploaded Image',
        use_container_width=True
    )

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")

    temp_file.write(uploaded_file.getvalue())
    temp_file.close()

    result, confidence, sharpness, fuzzy_output = predict_image(temp_file.name)
    st.success(f"Prediction: {result}")

    st.write(f"CNN Confidence: {confidence:.2f}%")
    st.write(f"Image Sharpness: {sharpness:.2f}")
    st.write(f"Fuzzy Decision Score: {fuzzy_output:.2f}")

    if result == "FAKE":
        st.error("Potential Deepfake Detected")

    elif result == "REAL":
        st.info("Image Appears Authentic")

    else:
        st.warning("Prediction Uncertain")