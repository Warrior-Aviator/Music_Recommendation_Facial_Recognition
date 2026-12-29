from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from emotion_classifier import BlendshapeEmotionClassifier, EMOTION_CLASSES

DEFAULT_DATA_DIR = Path("data/blendshapes")
DEFAULT_MODEL_PATH = Path("models/blendshape_emotion_model.keras")
DEFAULT_LABELS_PATH = Path("models/labels.npy")
EXPECTED_DIM = 52


def collect_emotion_samples(
    emotion: str,
    samples: int,
    data_dir: Path,
    camera_index: int = 0,
    append: bool = True,
) -> Path:
    """Capture 52-D FaceLandmarker blendshape vectors from a webcam."""
    emotion_norm = emotion.strip().capitalize()
    if emotion_norm not in EMOTION_CLASSES:
        raise ValueError(f"Emotion must be one of {EMOTION_CLASSES}, got '{emotion}'.")

    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / f"{emotion_norm}.npy"

    existing: list[np.ndarray] = []
    if append and out_path.exists():
        prev = np.load(out_path)
        if prev.ndim == 2 and prev.shape[1] == EXPECTED_DIM:
            existing.append(prev.astype(np.float32))

    recorded: list[np.ndarray] = []
    start_ms = int(time.monotonic() * 1000)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam at index {camera_index}.")

    print(f"Recording '{emotion_norm}' -> target {samples} new samples. Press ESC to stop early.")
    try:
        with BlendshapeEmotionClassifier(auto_download=True) as classifier:
            while len(recorded) < samples:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                ts_ms = int(time.monotonic() * 1000) - start_ms
                pred = classifier.predict_bgr(frame)

                display = frame.copy()
                if pred is not None and pred.feature_vector.shape[0] == EXPECTED_DIM:
                    recorded.append(pred.feature_vector.astype(np.float32))
                    status = f"{emotion_norm}: {len(recorded)}/{samples} (heuristic: {pred.emotion})"
                    color = (0, 220, 0)
                else:
                    status = f"{emotion_norm}: {len(recorded)}/{samples} (no face detected)"
                    color = (0, 180, 255)

                cv2.putText(display, status, (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.imshow("Blendshape Recorder", display)

                if (cv2.waitKey(1) & 0xFF) == 27:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not recorded:
        raise RuntimeError("No valid 52-D blendshape samples were recorded.")

    new_arr = np.vstack(recorded).astype(np.float32)
    final_arr = np.vstack(existing + [new_arr]) if existing else new_arr
    np.save(out_path, final_arr)
    print(f"Saved {final_arr.shape[0]} total samples to {out_path}")
    return out_path


def load_dataset(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate per-emotion .npy files into (X, y_onehot)."""
    features: list[np.ndarray] = []
    labels: list[int] = []

    for idx, label in enumerate(EMOTION_CLASSES):
        path = data_dir / f"{label}.npy"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Record samples for '{label}' first with --record {label}."
            )
        arr = np.load(path)
        if arr.ndim != 2 or arr.shape[1] != EXPECTED_DIM:
            raise ValueError(f"{path} must have shape (N, {EXPECTED_DIM}), got {arr.shape}.")
        features.append(arr.astype(np.float32))
        labels.append(np.full(arr.shape[0], idx, dtype=np.int32))

    X = np.vstack(features)
    y_idx = np.concatenate(labels)
    y_onehot = keras.utils.to_categorical(y_idx, num_classes=len(EMOTION_CLASSES))
    return X, y_onehot


def compute_class_weights(y_onehot: np.ndarray) -> dict[int, float]:
    """Inverse-frequency weights to reduce bias from uneven sample counts."""
    counts = y_onehot.sum(axis=0)
    total = float(y_onehot.shape[0])
    num_classes = len(EMOTION_CLASSES)
    weights: dict[int, float] = {}
    for i in range(num_classes):
        weights[i] = total / (num_classes * max(counts[i], 1.0))
    return weights


def build_classifier(input_dim: int = EXPECTED_DIM, num_classes: int = len(EMOTION_CLASSES)) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.BatchNormalization(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_model(
    data_dir: Path,
    model_path: Path,
    labels_path: Path,
    epochs: int = 40,
    batch_size: int = 32,
    seed: int = 42,
) -> None:
    tf.keras.utils.set_random_seed(seed)
    X, y_onehot = load_dataset(data_dir)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    X, y_onehot = X[perm], y_onehot[perm]

    model = build_classifier(input_dim=X.shape[1], num_classes=len(EMOTION_CLASSES))
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        X,
        y_onehot,
        validation_split=0.2,
        epochs=epochs,
        batch_size=min(batch_size, max(1, len(X) // 4)),
        class_weight=compute_class_weights(y_onehot),
        callbacks=callbacks,
        verbose=1,
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    np.save(labels_path, np.array(EMOTION_CLASSES))

    best_val_acc = max(history.history.get("val_accuracy", [0.0]))
    print(f"Saved model to {model_path} (peak val_accuracy: {best_val_acc:.3f})")
    print(f"Saved labels to {labels_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record 52-D blendshapes and train a Keras emotion classifier.")
    parser.add_argument("--record", type=str, default=None, help="Emotion class to record (e.g., Happy).")
    parser.add_argument("--samples", type=int, default=150, help="Number of frames to record per run.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .npy instead of appending.")
    parser.add_argument("--train", action="store_true", help="Train Keras classifier from recorded .npy files.")
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory for .npy datasets.")
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH, help="Output .keras model path.")
    parser.add_argument("--labels-out", type=Path, default=DEFAULT_LABELS_PATH, help="Output labels.npy path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.record:
        collect_emotion_samples(
            emotion=args.record,
            samples=args.samples,
            data_dir=args.data_dir,
            camera_index=args.camera,
            append=not args.overwrite,
        )
    if args.train:
        train_model(
            data_dir=args.data_dir,
            model_path=args.model_out,
            labels_path=args.labels_out,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
    if not args.record and not args.train:
        print("Pass --record <Emotion> to collect samples, --train to train, or both.")


if __name__ == "__main__":
    main()