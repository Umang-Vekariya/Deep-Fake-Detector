"""Shared, deterministic video preprocessing for training and inference."""

import json
import os
import random
import ssl
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


class VideoError(ValueError):
    """The video could not provide enough usable frames."""


@dataclass(frozen=True)
class FrameConfig:
    image_size: int = 128
    frames_per_video: int = 8
    min_frames: int = 3
    top_k: int = 3
    threshold: float = 0.5

    def __post_init__(self):
        for name in ("image_size", "frames_per_video", "min_frames", "top_k"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32 for MobileNetV2")
        if self.min_frames > self.frames_per_video:
            raise ValueError("min_frames cannot exceed frames_per_video")
        if self.top_k > self.min_frames:
            raise ValueError("top_k cannot exceed min_frames")
        if not 0 < self.threshold < 1:
            raise ValueError("threshold must be between 0 and 1")


def list_videos(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"Video directory does not exist: {folder}")
    return sorted(
        (
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        ),
        key=lambda path: path.name,
    )


def split_videos(videos, validation_fraction=0.2, seed=42):
    """Split each class by video before extracting any training batches."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    rng = random.Random(seed)
    training, validation = [], []
    for label, name in ((0, "real"), (1, "fake")):
        members = sorted((Path(p), y) for p, y in videos if y == label)
        if len(members) < 2:
            raise ValueError(f"Need at least 2 readable {name} videos for training and validation")
        rng.shuffle(members)
        count = min(len(members) - 1, max(1, round(len(members) * validation_fraction)))
        validation.extend(members[:count])
        training.extend(members[count:])
    rng.shuffle(training)
    rng.shuffle(validation)
    return training, validation


class FrameExtractor:
    def __init__(self, config=FrameConfig()):
        import cv2

        self.config = config
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if self.face_cascade.empty():
            raise RuntimeError("OpenCV's face detector could not be loaded; reinstall dependencies")

    def _prepare(self, frame):
        import cv2
        import numpy as np

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=5, minSize=(40, 40)
        )
        if len(faces):
            x, y, width, height = max(faces, key=lambda box: int(box[2]) * int(box[3]))
            frame = frame[y : y + height, x : x + width]
        # ImageNet weights expect RGB; OpenCV decodes BGR.
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (self.config.image_size, self.config.image_size))
        return frame.astype(np.float32) / 127.5 - 1.0

    def extract(self, video_path):
        import cv2
        import numpy as np

        video_path = Path(video_path)
        if not video_path.is_file():
            raise VideoError(f"Video does not exist: {video_path}")
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                raise VideoError(f"Cannot open video: {video_path}")
            raw_length = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            length = int(raw_length) if np.isfinite(raw_length) else 0
            frames = []
            if length > 0:
                # Unique positions keep a one-frame clip from passing min_frames.
                positions = np.unique(
                    np.linspace(0, length - 1, self.config.frames_per_video, dtype=int)
                )
                for position in positions:
                    if position and not cap.set(cv2.CAP_PROP_POS_FRAMES, int(position)):
                        raise VideoError(f"Cannot seek within video: {video_path}")
                    success, frame = cap.read()
                    if success:
                        frames.append(self._prepare(frame))
            else:
                # Some containers omit frame counts. Reservoir sampling keeps memory bounded.
                reservoir = []
                rng = random.Random(0)
                count = 0
                while True:
                    success, frame = cap.read()
                    if not success:
                        break
                    if count < self.config.frames_per_video:
                        reservoir.append((count, frame))
                    else:
                        index = rng.randrange(count + 1)
                        if index < self.config.frames_per_video:
                            reservoir[index] = (count, frame)
                    count += 1
                frames = [
                    self._prepare(frame) for _, frame in sorted(reservoir, key=lambda item: item[0])
                ]
            if len(frames) < self.config.min_frames:
                raise VideoError(
                    f"Only {len(frames)} readable sampled frames in {video_path}; "
                    f"need {self.config.min_frames}"
                )
            return np.stack(frames)
        except cv2.error as error:
            raise VideoError(f"Cannot decode video {video_path}: {error}") from error
        finally:
            cap.release()


def aggregate_probabilities(predictions, top_k=3, expected_frames=None):
    import numpy as np

    values = np.asarray(predictions, dtype=np.float64)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or not len(values):
        raise ValueError("Model must return one fake probability per frame")
    if expected_frames is not None and len(values) != expected_frames:
        raise ValueError("Model returned a different number of probabilities than input frames")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Model returned invalid probabilities")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if top_k > len(values):
        raise ValueError("top_k cannot exceed the number of probabilities")
    return float(np.sort(values)[-top_k:].mean())


def metadata_path(model_path):
    path = Path(model_path)
    return path.with_suffix(path.suffix + ".json")


def save_config(model_path, config):
    metadata_path(model_path).write_text(
        json.dumps(
            {
                "format_version": 1,
                "preprocessing": "rgb_minus_one_to_one",
                "labels": {"real": 0, "fake": 1},
                "frames": asdict(config),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def load_config(model_path):
    path = metadata_path(model_path)
    if not path.is_file():
        raise ValueError(
            f"Model configuration is missing: {path}. Train with train_model_fast.py; "
            "older models must be retrained for RGB preprocessing."
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload["format_version"] != 1
            or payload["preprocessing"] != "rgb_minus_one_to_one"
            or payload["labels"] != {"real": 0, "fake": 1}
        ):
            raise ValueError("Unsupported model configuration")
        return FrameConfig(**payload["frames"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid model configuration {path}: {error}") from error


def configure_runtime():
    os.environ.setdefault("KERAS_HOME", str(ROOT / ".cache" / "keras"))
    # Python.org macOS installs can have no default trust store until their
    # certificate setup script runs. Respect configured/system stores first.
    if not os.environ.get("SSL_CERT_FILE") and not os.environ.get("SSL_CERT_DIR"):
        paths = ssl.get_default_verify_paths()
        if paths.cafile is None and paths.capath is None:
            import certifi

            os.environ["SSL_CERT_FILE"] = certifi.where()


def require_tensorflow():
    configure_runtime()
    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow is unavailable. Use Python 3.10–3.13 and install requirements.txt "
            "inside the project virtual environment."
        ) from error
    return tf
