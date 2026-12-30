import io
from pathlib import Path

import cv2
import keras
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

MODEL_PATH = Path(__file__).parent / "emotion_model.keras"
# Model output order: the 5 training folders in alphabetical order
LABELS = ["Angry", "Happy", "Neutral", "Sad", "Surprised"]


@st.cache_resource
def load_resources():
    model = keras.models.load_model(MODEL_PATH, compile=False)
    if model.output_shape[-1] != len(LABELS):
        raise ValueError(f"Expected {len(LABELS)} classes, got {model.output_shape[-1]}.")
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return model, detector


def predict(model, crops):
    """Average each face with its mirror image for steadier scores."""
    x = np.stack([cv2.resize(c, (48, 48)) for c in crops]).astype("float32")[..., None]
    batch = np.concatenate([x, x[:, :, ::-1]])  # the model rescales pixels itself
    probs = np.asarray(model(batch, training=False))
    return (probs[:len(x)] + probs[len(x):]) / 2


def analyze(image, model, detector, neighbors=5, whole_image=False):
    """Return (annotated RGB image, face crops, scores for each face)."""
    img = np.array(ImageOps.exif_transpose(image).convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if whole_image:
        boxes = [(0, 0, img.shape[1], img.shape[0])]
    else:
        boxes = detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=neighbors, minSize=(40, 40))
        boxes = sorted(boxes, key=lambda b: b[0])  # number faces left to right
    if len(boxes) == 0:
        return img, [], []

    crops = [img[y:y+h, x:x+w].copy() for x, y, w, h in boxes]
    results = predict(model, [gray[y:y+h, x:x+w] for x, y, w, h in boxes])

    scale = max(img.shape[:2]) / 900  # keep labels readable on large photos
    thick = max(2, round(2 * scale))
    for i, ((x, y, w, h), probs) in enumerate(zip(boxes, results), start=1):
        text = f"{i}: {LABELS[probs.argmax()]} {probs.max():.0%}"
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), thick)
        cv2.putText(img, text, (int(x), int(max(y - 10, 30 * scale))),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.6, 0.8 * scale), (0, 255, 0), thick)
    return img, crops, results


def main():
    st.set_page_config(page_title="Facial expression recognition", layout="wide")
    st.title("Facial expression recognition")
    st.caption("Predictions describe how a face looks, not what a person actually feels.")

    with st.sidebar:
        st.header("Settings")
        neighbors = st.slider("Face detection strictness", 2, 10, 5,
                              help="Lower finds more faces. Higher removes false detections.")
        min_conf = st.slider("Mark as low confidence below (%)", 0, 90, 50, step=5)
        whole = st.checkbox("Image is already a cropped face", help="Skips face detection.")

    try:
        model, detector = load_resources()
    except Exception as e:
        st.error(f"Could not load emotion_model.keras from the app folder.\n\n{e}")
        st.stop()

    source = st.radio("Image source", ["Upload a photo", "Use camera"], horizontal=True)
    if source == "Upload a photo":
        file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png", "bmp", "webp"])
    else:
        file = st.camera_input("Take a photo")

    if file:
        show_results(file, model, detector, neighbors, min_conf, whole)
    else:
        st.info("Add a photo to see the predicted expression.")


def show_results(file, model, detector, neighbors, min_conf, whole):
    try:
        image = Image.open(file)
        image.load()
    except Exception:
        st.error("Could not read this image. Try another JPG or PNG.")
        return

    annotated, crops, results = analyze(image, model, detector, neighbors, whole)
    photo, panel = st.columns([3, 2], gap="large")

    with photo:
        st.image(annotated, width="stretch")
        if len(results):
            buf = io.BytesIO()
            Image.fromarray(annotated).save(buf, format="PNG")
            st.download_button("Download labelled image", buf.getvalue(),
                               "expression_result.png", "image/png")

    with panel:
        if len(results) == 0:
            st.warning("No face found. Use a front-facing photo with good light, "
                       "or lower the detection strictness in Settings.")
            return
        for i, (crop, probs) in enumerate(zip(crops, results), start=1):
            with st.container(border=True):
                thumb, verdict = st.columns([1, 3], vertical_alignment="center")
                thumb.image(crop, width="stretch")
                top = probs.argmax()
                verdict.caption(f"Face {i}: predicted expression")
                verdict.markdown(
                    f"<div style='font-size:2.6rem;font-weight:700;line-height:1.1'>"
                    f"{LABELS[top]}</div>", unsafe_allow_html=True)
                verdict.write(f"Confidence: {probs[top]:.1%}")
                if probs[top] * 100 < min_conf:
                    verdict.warning("Low confidence")

                st.write("**Probability of each class**")
                for label, p in zip(LABELS, probs):
                    st.progress(float(min(p, 1.0)), text=f"{label}: {p:.1%}")


if __name__ == "__main__":
    main()