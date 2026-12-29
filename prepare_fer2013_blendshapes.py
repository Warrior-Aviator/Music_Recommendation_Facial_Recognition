from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from emotion_classifier import BlendshapeEmotionClassifier, EMOTION_CLASSES

FER_TO_CLASS = {
    "happy": "Happy",
    "sad": "Sad",
    "angry": "Angry",
    "surprise": "Surprise",
    "neutral": "Neutral",
}
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def extract_split(
    split_dir: Path,
    out_dir: Path,
    classifier: BlendshapeEmotionClassifier,
    upscale_to: int = 256,
    max_per_class: int | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    for fer_name, target_label in FER_TO_CLASS.items():
        src_dir = split_dir / fer_name
        if not src_dir.exists():
            print(f"[skip] Missing {src_dir}")
            continue

        vectors: list[np.ndarray] = []
        seen = 0
        detected = 0

        for path in sorted(src_dir.iterdir()):
            if path.suffix.lower() not in EXTS:
                continue
            seen += 1
            img = cv2.imread(str(path))
            if img is None:
                continue
            if upscale_to > 0:
                img = cv2.resize(img, (upscale_to, upscale_to), interpolation=cv2.INTER_CUBIC)

            pred = classifier.predict_bgr(img)
            if pred is not None and pred.feature_vector.shape[0] == 52:
                vectors.append(pred.feature_vector.astype(np.float32))
                detected += 1
                if max_per_class is not None and detected >= max_per_class:
                    break

        if vectors:
            arr = np.vstack(vectors)
            np.save(out_dir / f"{target_label}.npy", arr)
            print(f"[{split_dir.name}] {target_label}: {detected}/{seen} images -> {arr.shape}")
        else:
            print(f"[{split_dir.name}] {target_label}: 0/{seen} images detected")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 52-D FaceLandmarker blendshapes from FER-2013.")
    parser.add_argument("--fer-root", type=Path, required=True, help="Folder containing train/ and test/.")
    parser.add_argument("--train-out", type=Path, default=Path("data/blendshapes"))
    parser.add_argument("--test-out", type=Path, default=Path("data/blendshapes_test"))
    parser.add_argument("--upscale", type=int, default=256, help="Resize 48x48 FER images before detection.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional cap for faster runs.")
    args = parser.parse_args()

    with BlendshapeEmotionClassifier(auto_download=True) as clf:
        extract_split(args.fer_root / "train", args.train_out, clf, args.upscale, args.max_per_class)
        extract_split(args.fer_root / "test", args.test_out, clf, args.upscale, args.max_per_class)

    assert set(EMOTION_CLASSES) == set(FER_TO_CLASS.values())


if __name__ == "__main__":
    main()