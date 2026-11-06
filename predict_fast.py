"""Predict video fake probabilities from a directory or an optional CSV manifest."""

import argparse
import csv
import logging
import tempfile
from pathlib import Path

from deepfake_utils import (
    ROOT,
    FrameExtractor,
    VideoError,
    aggregate_probabilities,
    list_videos,
    load_config,
    require_tensorflow,
)

LOGGER = logging.getLogger(__name__)


def load_rows(test_dir, input_csv=None):
    test_dir = Path(test_dir)
    if not test_dir.is_dir():
        raise ValueError(f"Video directory does not exist: {test_dir}")
    if input_csv is None:
        rows = [{"filename": path.name} for path in list_videos(test_dir)]
        fields = ["filename"]
    else:
        with Path(input_csv).open(newline="", encoding="utf-8-sig") as stream:
            try:
                reader = csv.DictReader(stream, strict=True)
                fields = reader.fieldnames or []
                if "filename" not in fields or len(fields) != len(set(fields)):
                    raise ValueError("Input CSV must have unique headers and a filename column")
                rows = list(reader)
            except csv.Error as error:
                raise ValueError(f"Malformed input CSV: {error}") from error
    if not rows:
        raise ValueError("No videos to predict")
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("Input CSV contains an incomplete or malformed row")
        filename = row["filename"]
        if not filename or not filename.strip():
            raise ValueError("Input CSV contains an empty filename")
        path = (test_dir / filename).resolve()
        if Path(filename).is_absolute() or not path.is_relative_to(test_dir.resolve()):
            raise ValueError(f"Video filename must stay inside test-dir: {filename}")
    return rows, [
        field for field in fields if field not in {"label", "probability", "status", "error"}
    ]


def predict_rows(model, rows, test_dir, extractor, skip_errors=False):
    results = []
    for index, row in enumerate(rows, 1):
        result = dict(row)
        try:
            frames = extractor.extract(Path(test_dir) / row["filename"])
        except VideoError as error:
            if not skip_errors:
                raise
            LOGGER.warning("%s", error)
            result.update(label="", probability="", status="error", error=str(error))
        else:
            probability = aggregate_probabilities(
                model.predict(frames, verbose=0),
                extractor.config.top_k,
                expected_frames=len(frames),
            )
            result.update(
                label=int(probability >= extractor.config.threshold), probability=probability
            )
            if skip_errors:
                result.update(status="ok", error="")
        results.append(result)
        LOGGER.info("Processed %s/%s: %s", index, len(rows), row["filename"])
    return results


def write_results(output, rows, fields):
    """Replace the output only after every prediction and CSV write succeeds."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--test-dir", type=Path, default=ROOT / "test")
    result.add_argument(
        "--input-csv", type=Path, help="Optional CSV with a filename column; preserves row order"
    )
    result.add_argument("--model", type=Path, default=ROOT / "deepfake_fast.keras")
    result.add_argument("--output", type=Path, default=ROOT / "submission.csv")
    result.add_argument(
        "--skip-errors",
        action="store_true",
        help="Write blank predictions with status/error columns for unreadable videos",
    )
    return result


def predict(args):
    if not args.model.is_file():
        raise ValueError(f"Trained model not found: {args.model}. Run train_model_fast.py first.")
    config = load_config(args.model)
    rows, fields = load_rows(args.test_dir, args.input_csv)
    protected = [
        args.model.resolve(),
        args.model.with_suffix(args.model.suffix + ".json").resolve(),
    ]
    protected.extend((args.test_dir / row["filename"]).resolve() for row in rows)
    if args.input_csv:
        protected.append(args.input_csv.resolve())
    if args.output.resolve() in protected:
        raise ValueError(
            "Output path must differ from the model, configuration, input CSV, and videos"
        )
    tf = require_tensorflow()
    model = tf.keras.models.load_model(args.model, compile=False)
    expected = (config.image_size, config.image_size, 3)
    if isinstance(model.input_shape, list) or tuple(model.input_shape[1:]) != expected:
        raise ValueError(f"Model input shape does not match its configuration: expected {expected}")
    if isinstance(model.output_shape, list) or tuple(model.output_shape[1:]) != (1,):
        raise ValueError("Model must return one fake probability per frame")
    results = predict_rows(model, rows, args.test_dir, FrameExtractor(config), args.skip_errors)
    fields += ["label", "probability"]
    if args.skip_errors:
        fields += ["status", "error"]
    write_results(args.output, results, fields)
    LOGGER.info("Saved %s predictions to %s", len(results), args.output)


def main(argv=None):
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        predict(args)
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        argument_parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
