# Music_Recommendation_Facial_Recognition
# Emotion-Based Music Recommendation System

A real-time Streamlit web app that detects facial emotions using **MediaPipe Tasks `FaceLandmarker` (52 blendshape features)** and a **Keras classifier** trained on FER-2013, then recommends mood-matched music on YouTube filtered by language and artist.

## Features
- **52-D Blendshape Pipeline:** Uses MediaPipe `FaceLandmarker` instead of legacy `mp.solutions.holistic`.
- **Custom Keras Classifier + Fallback:** Loads `models/blendshape_emotion_model.keras` when available, with an automatic rule-based blendshape heuristic fallback.
- **Browser-Safe UI:** Uses `st.camera_input` and `st.session_state` so emotion state persists cleanly across Streamlit reruns.
- **Supported Emotions:** `Happy`, `Sad`, `Angry`, `Surprise`, `Neutral`.

## Project Structure
```text
├── app.py                           # Streamlit UI & YouTube recommender
├── emotion_classifier.py            # MediaPipe FaceLandmarker + heuristic/Keras wrapper
├── prepare_fer2013_blendshapes.py   # Offline FER-2013 -> 52-D .npy extractor
├── train_blendshape_classifier.py   # Blendshape recorder & Keras model trainer
├── models/
│   ├── blendshape_emotion_model.keras
│   └── labels.npy
└── requirements.txt

## Quick Start
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py

## Retraining (Optional)
Download FER-2013 from Kaggle (with train/ and test/ folders), then run:
python prepare_fer2013_blendshapes.py --fer-root "path/to/FER_2013_Dataset"
python train_blendshape_classifier.py --train --epochs 40
