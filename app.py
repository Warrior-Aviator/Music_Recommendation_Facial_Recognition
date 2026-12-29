from pathlib import Path
import urllib.parse

import cv2
import numpy as np
import streamlit as st
from tensorflow import keras

from emotion_classifier import BlendshapeEmotionClassifier, EMOTION_CLASSES

MODEL_PATH = Path("models/blendshape_emotion_model.keras")
LABELS_PATH = Path("models/labels.npy")
LANDMARKER_PATH = Path("models/face_landmarker.task")

st.set_page_config(
    page_title="Emotion Music Recommender",
    page_icon="🎵",
    layout="centered",
)

st.title("Emotion-Based Music Recommender")
st.caption("Capture a selfie with MediaPipe FaceLandmarker blendshapes and get mood-matched YouTube results.")

# Initialize persistent UI state across Streamlit reruns
if "detected_emotion" not in st.session_state:
    st.session_state.detected_emotion = ""
if "confidence" not in st.session_state:
    st.session_state.confidence = 0.0
if "scores" not in st.session_state:
    st.session_state.scores = {}
if "last_photo_id" not in st.session_state:
    st.session_state.last_photo_id = None


def _align_probs_to_classes(probs: np.ndarray, model_labels: list[str] | None) -> np.ndarray:
    """Reorder predicted probabilities to match EMOTION_CLASSES if labels.npy is present."""
    probs = np.asarray(probs, dtype=np.float32).ravel()
    if probs.shape[0] != len(EMOTION_CLASSES):
        raise ValueError(
            f"Expected {len(EMOTION_CLASSES)} probabilities, got {probs.shape[0]}."
        )
    if not model_labels:
        return probs

    label_to_idx = {str(lbl).strip().capitalize(): i for i, lbl in enumerate(model_labels)}
    aligned = np.zeros(len(EMOTION_CLASSES), dtype=np.float32)
    for target_idx, target_label in enumerate(EMOTION_CLASSES):
        src_idx = label_to_idx.get(target_label)
        if src_idx is None or src_idx >= probs.shape[0]:
            return probs
        aligned[target_idx] = probs[src_idx]
    return aligned


@st.cache_resource
def load_classifier() -> tuple[BlendshapeEmotionClassifier, str]:
    custom_predictor = None
    mode = "heuristic fallback"
    warning_msg: str | None = None

    model_labels: list[str] | None = None
    if LABELS_PATH.exists():
        try:
            loaded_labels = np.load(LABELS_PATH, allow_pickle=True)
            model_labels = [str(x) for x in loaded_labels.tolist()]
        except Exception:
            model_labels = None

    if MODEL_PATH.exists():
        try:
            keras_model = keras.models.load_model(MODEL_PATH)

            def _predict(features: np.ndarray) -> np.ndarray:
                raw_preds = keras_model.predict(features, verbose=0)
                first_row = np.asarray(raw_preds, dtype=np.float32)[0]
                return _align_probs_to_classes(first_row, model_labels)

            custom_predictor = _predict
            mode = "custom Keras blendshape model"
        except Exception as exc:
            warning_msg = f"Could not load {MODEL_PATH} ({exc}); using heuristic fallback."

    classifier = BlendshapeEmotionClassifier(
        model_path=LANDMARKER_PATH,
        custom_predictor=custom_predictor,
        auto_download=True,
    )
    if warning_msg:
        mode = f"{mode} — {warning_msg}"
    return classifier, mode


def decode_uploaded_photo(uploaded_file) -> np.ndarray:
    file_bytes = np.asarray(bytearray(uploaded_file.getvalue()), dtype=np.uint8)
    frame_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        raise ValueError("Unable to decode image from camera input.")
    return cv2.flip(frame_bgr, 1)


def build_youtube_search_url(emotion: str, language: str, singer: str) -> str:
    mood_suffix = {
        "Happy": "upbeat party songs",
        "Sad": "emotional acoustic songs",
        "Angry": "intense rock workout songs",
        "Surprise": "trending viral songs",
        "Neutral": "chill lo-fi songs",
    }.get(emotion, "songs")

    parts = [language.strip(), emotion.strip(), singer.strip(), mood_suffix]
    query = " ".join(p for p in parts if p)
    return f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(query)}"


classifier, model_mode = load_classifier()
st.caption(f"Classifier mode: **{model_mode}**")

language = st.text_input("Preferred Language", placeholder="e.g., Hindi, Punjabi, English")
singer = st.text_input("Favorite Singer / Artist (optional)", placeholder="e.g., Arijit Singh, Karan Aujla")

photo = st.camera_input("Take a snapshot to detect your mood")

if photo is not None:
    photo_id = f"{photo.name}:{photo.size}"
    if photo_id != st.session_state.last_photo_id:
        try:
            frame_bgr = decode_uploaded_photo(photo)
            prediction = classifier.predict_bgr(frame_bgr)
        except Exception as exc:
            st.error(f"Emotion detection failed: {exc}")
            prediction = None

        st.session_state.last_photo_id = photo_id
        if prediction is None:
            st.warning("No face detected in the snapshot. Try better lighting or select a mood manually below.")
        else:
            st.session_state.detected_emotion = prediction.emotion
            st.session_state.confidence = prediction.confidence
            st.session_state.scores = prediction.scores

default_idx = (
    EMOTION_CLASSES.index(st.session_state.detected_emotion)
    if st.session_state.detected_emotion in EMOTION_CLASSES
    else 4  # Neutral
)

selected_emotion = st.selectbox(
    "Emotion to Recommend For",
    options=list(EMOTION_CLASSES),
    index=default_idx,
)

if st.session_state.detected_emotion:
    st.info(
        f"Detected: **{st.session_state.detected_emotion}** "
        f"({st.session_state.confidence * 100:.1f}% confidence)"
    )
    if st.session_state.scores:
        with st.expander("Blendshape class probabilities"):
            st.json({k: round(v, 3) for k, v in st.session_state.scores.items()})

if st.button("Recommend Me Songs", type="primary", use_container_width=True):
    yt_url = build_youtube_search_url(selected_emotion, language, singer)
    st.success(f"Ready for **{selected_emotion}** mood.")
    st.link_button("Open YouTube Recommendations", yt_url, use_container_width=True)
    st.code(yt_url, language="text")