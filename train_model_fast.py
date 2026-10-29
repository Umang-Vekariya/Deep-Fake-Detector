"""Train a MobileNetV2 frame classifier and evaluate held-out videos."""

import argparse
import json
import logging
from pathlib import Path

from deepfake_utils import (
    ROOT,
    FrameConfig,
    FrameExtractor,
    VideoError,
    aggregate_probabilities,
    list_videos,
    require_tensorflow,
    save_config,
    split_videos,
)

LOGGER = logging.getLogger(__name__)


def build_model(config, weights="imagenet"):
    tf = require_tensorflow()
    try:
        base = tf.keras.applications.MobileNetV2(
            weights=weights,
            include_top=False,
            input_shape=(config.image_size, config.image_size, 3),
        )
    except Exception as error:
        # Keras raises a plain Exception for weight download failures.
        raise RuntimeError(
            f"Could not initialize MobileNetV2. The first training run needs internet "
            f"access to download ImageNet weights. Details: {error}"
        ) from error
    # Train the classifier first; keep ImageNet features and batch statistics fixed.
    base.trainable = False
    inputs = tf.keras.Input(shape=(config.image_size, config.image_size, 3))
    features = base(inputs, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.Dense(256, activation="relu")(features)
    features = tf.keras.layers.Dropout(0.35)(features)
    features = tf.keras.layers.Dense(64, activation="relu")(features)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(features)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.02),
        metrics=["accuracy"],
        jit_compile=False,
    )
    return model


def make_dataset(videos, extractor, batch_size, seed, shuffle):
    """Decode a few videos at a time instead of loading the dataset into RAM."""
    import math
    import random

    import numpy as np

    tf = require_tensorflow()

    class VideoBatches(tf.keras.utils.PyDataset):
        def __init__(self):
            super().__init__(workers=1, use_multiprocessing=False, max_queue_size=1)
            self.videos = list(videos)
            self.videos_per_batch = max(1, batch_size // extractor.config.frames_per_video)
            self.rng = random.Random(seed)
            if shuffle:
                self.rng.shuffle(self.videos)

        def __len__(self):
            return math.ceil(len(self.videos) / self.videos_per_batch)

        def __getitem__(self, index):
            if not 0 <= index < len(self):
                raise IndexError(index)
            start = index * self.videos_per_batch
            features, labels = [], []
            for path, label in self.videos[start : start + self.videos_per_batch]:
                # Videos were checked before splitting. A later read error must stop training.
                frames = extractor.extract(path)
                features.append(frames)
                labels.extend([label] * len(frames))
            return np.concatenate(features), np.asarray(labels, dtype=np.float32).reshape(-1, 1)

        def on_epoch_end(self):
            if shuffle:
                self.rng.shuffle(self.videos)

    return VideoBatches()


def evaluate_videos(model, videos, extractor):
    correct = 0
    for path, label in videos:
        frames = extractor.extract(path)
        probability = aggregate_probabilities(
            model.predict(frames, verbose=0),
            extractor.config.top_k,
            expected_frames=len(frames),
        )
        correct += int((probability >= extractor.config.threshold) == label)
    if not videos:
        raise ValueError("No validation videos available")
    return correct / len(videos)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--train-dir", type=Path, default=ROOT / "train")
    result.add_argument("--model", type=Path, default=ROOT / "deepfake_fast.keras")
    result.add_argument("--epochs", type=int, default=7)
    result.add_argument(
        "--batch-size", type=int, default=64, help="Maximum sampled frames per batch"
    )
    result.add_argument("--validation-fraction", type=float, default=0.2)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--image-size", type=int, default=128)
    result.add_argument("--frames-per-video", type=int, default=8)
    result.add_argument("--min-frames", type=int, default=3)
    result.add_argument("--top-k", type=int, default=3)
    result.add_argument("--threshold", type=float, default=0.5)
    return result


def train(args):
    config = FrameConfig(
        args.image_size, args.frames_per_video, args.min_frames, args.top_k, args.threshold
    )
    if args.epochs < 1 or args.batch_size < config.frames_per_video:
        raise ValueError("epochs must be positive and batch-size must be at least frames-per-video")
    if not 0 < args.validation_fraction < 1:
        raise ValueError("validation-fraction must be between 0 and 1")
    if args.model.suffix != ".keras":
        raise ValueError("Model output must end in .keras")
    candidates = [
        (path, label)
        for label, name in ((0, "real"), (1, "fake"))
        for path in list_videos(args.train_dir / name)
    ]
    # Validate class sizes before loading TensorFlow or downloading weights.
    split_videos(candidates, args.validation_fraction, args.seed)
    extractor = FrameExtractor(config)
    usable, skipped = [], []
    for path, label in candidates:
        try:
            extractor.extract(path)
        except VideoError as error:
            LOGGER.warning("Skipping %s", error)
            skipped.append({"path": str(path), "error": str(error)})
        else:
            usable.append((path, label))
    training, validation = split_videos(usable, args.validation_fraction, args.seed)
    LOGGER.info(
        "Training: %s videos; validation: %s; skipped: %s",
        len(training),
        len(validation),
        len(skipped),
    )
    tf = require_tensorflow()
    tf.keras.utils.set_random_seed(args.seed)
    training_data = make_dataset(training, extractor, args.batch_size, args.seed, True)
    validation_data = make_dataset(validation, extractor, args.batch_size, args.seed, False)
    model = build_model(config)
    model.fit(
        training_data,
        validation_data=validation_data,
        epochs=args.epochs,
        shuffle=False,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            ),
            tf.keras.callbacks.TerminateOnNaN(),
        ],
    )
    accuracy = evaluate_videos(model, validation, extractor)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model)
    save_config(args.model, config)
    report = {
        "seed": args.seed,
        "training_videos": [str(p) for p, _ in training],
        "validation_videos": [str(p) for p, _ in validation],
        "skipped_videos": skipped,
        "video_validation_accuracy": accuracy,
    }
    args.model.with_suffix(".metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    LOGGER.info("Video validation accuracy: %.2f%% (%s videos)", accuracy * 100, len(validation))
    LOGGER.info("Saved model and preprocessing configuration: %s", args.model)


def main(argv=None):
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        train(args)
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        argument_parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
