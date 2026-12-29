from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)
EMOTION_CLASSES = ("Happy", "Sad", "Angry", "Surprise", "Neutral")


@dataclass
class EmotionPrediction:
    emotion: str
    confidence: float
    scores: dict[str, float]
    blendshapes: dict[str, float]
    feature_vector: np.ndarray


def ensure_model_file(model_path: str | Path = "models/face_landmarker.task") -> Path:
    """Download the official MediaPipe FaceLandmarker bundle if not already present."""
    path = Path(model_path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class BlendshapeEmotionClassifier:
    """Extracts MediaPipe FaceLandmarker blendshapes and classifies 5 emotions."""

    def __init__(
        self,
        model_path: str | Path = "models/face_landmarker.task",
        custom_predictor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        running_mode: vision.RunningMode = vision.RunningMode.IMAGE,
        num_faces: int = 1,
        auto_download: bool = True,
    ) -> None:
        resolved_path = Path(model_path)
        if auto_download:
            resolved_path = ensure_model_file(resolved_path)

        base_options = mp_python.BaseOptions(model_asset_path=str(resolved_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=running_mode,
            num_faces=num_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._custom_predictor = custom_predictor

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "BlendshapeEmotionClassifier":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def predict_bgr(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> Optional[EmotionPrediction]:
        """Run inference on an OpenCV BGR image/frame. Returns None if no face is found."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        if timestamp_ms is not None:
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        else:
            result = self._landmarker.detect(mp_image)

        if not result.face_blendshapes:
            return None

        categories = result.face_blendshapes[0]
        blend_dict = {
            cat.category_name: 0.0 if cat.score is None else float(cat.score)
            for cat in categories
            if cat.category_name is not None
        }
        feature_vector = np.array(
            [0.0 if cat.score is None else float(cat.score) for cat in categories],
            dtype=np.float32,
        )

        if self._custom_predictor is not None:
            probs = np.asarray(
                self._custom_predictor(feature_vector[None, :]),
                dtype=np.float32,
            ).ravel()
            if probs.shape[0] != len(EMOTION_CLASSES):
                raise ValueError(
                    f"Expected {len(EMOTION_CLASSES)} class probabilities, got {probs.shape[0]}"
                )
            scores = {label: float(probs[i]) for i, label in enumerate(EMOTION_CLASSES)}
        else:
            scores = self._heuristic_scores(blend_dict)

        best_emotion = max(scores, key=lambda k: scores[k])
        return EmotionPrediction(
            emotion=best_emotion,
            confidence=scores[best_emotion],
            scores=scores,
            blendshapes=blend_dict,
            feature_vector=feature_vector,
        )

    @staticmethod
    def _heuristic_scores(b: dict[str, float]) -> dict[str, float]:
        """Lightweight rule-based emotion scoring from ARKit-style blendshapes."""

        def g(name: str, default: float = 0.0) -> float:
            val = b.get(name, default)
            return default if val is None else float(val)

        happy_raw = (
            0.55 * (g("mouthSmileLeft") + g("mouthSmileRight"))
            + 0.25 * (g("cheekSquintLeft") + g("cheekSquintRight"))
            - 0.20 * (g("mouthFrownLeft") + g("mouthFrownRight"))
        )
        sad_raw = (
            0.45 * (g("mouthFrownLeft") + g("mouthFrownRight"))
            + 0.30 * g("browInnerUp")
            + 0.15 * (g("mouthPressLeft") + g("mouthPressRight"))
        )
        angry_raw = (
            0.50 * (g("browDownLeft") + g("browDownRight"))
            + 0.20 * (g("noseSneerLeft") + g("noseSneerRight"))
            + 0.20 * (
                g("mouthShrugLower")
                + g("mouthTightenerLeft")
                + g("mouthTightenerRight")
            )
        )
        surprise_raw = (
            0.40 * (g("eyeWideLeft") + g("eyeWideRight"))
            + 0.35 * g("jawOpen")
            + 0.25 * (g("browOuterUpLeft") + g("browOuterUpRight"))
        )
        neutral_raw = max(0.15, 0.65 * g("_neutral", 0.5))

        raw = np.array(
            [
                max(0.0, happy_raw),
                max(0.0, sad_raw),
                max(0.0, angry_raw),
                max(0.0, surprise_raw),
                neutral_raw,
            ],
            dtype=np.float32,
        )
        total = float(raw.sum())
        if total <= 1e-6:
            probs = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        else:
            probs = raw / total

        return {label: float(probs[i]) for i, label in enumerate(EMOTION_CLASSES)}