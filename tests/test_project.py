"""Regression coverage with real tiny videos; no external dataset or weights needed."""

import csv
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from deepfake_utils import (
    FrameConfig,
    FrameExtractor,
    VideoError,
    aggregate_probabilities,
    configure_runtime,
    list_videos,
    load_config,
    metadata_path,
    save_config,
    split_videos,
)
from predict_fast import load_rows, predict_rows, write_results


@pytest.fixture
def video_factory(tmp_path):
    def create(name="clip.avi", count=12, color=(0, 0, 255)):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
        assert writer.isOpened(), "Test video encoder is unavailable"
        try:
            for _ in range(count):
                writer.write(np.full((64, 64, 3), color, dtype=np.uint8))
        finally:
            writer.release()
        return path

    return create


def test_extraction_is_deterministic_and_rgb(video_factory):
    video = video_factory()
    extractor = FrameExtractor()
    first = extractor.extract(video)
    np.testing.assert_array_equal(first, extractor.extract(video))
    assert first.shape == (8, 128, 128, 3)
    assert first.dtype == np.float32
    assert first.min() >= -1 and first.max() <= 1
    assert first[..., 0].mean() > 0.9
    assert first[..., 2].mean() < -0.9


def test_largest_face_is_selected():
    class Detector:
        def detectMultiScale(self, *args, **kwargs):
            return [(0, 0, 10, 10), (20, 20, 40, 40)]

    extractor = FrameExtractor()
    extractor.face_cascade = Detector()
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[20:60, 20:60, 2] = 255
    prepared = extractor._prepare(frame)
    assert prepared[..., 0].min() == 1


def test_short_video_is_not_duplicated_to_pass_validation(video_factory):
    video = video_factory(count=1)
    with pytest.raises(VideoError, match="Only 1 readable"):
        FrameExtractor().extract(video)


def test_corrupt_and_missing_videos_fail(tmp_path):
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"this is not a video")
    extractor = FrameExtractor()
    with pytest.raises(VideoError, match="Cannot open"):
        extractor.extract(bad)
    with pytest.raises(VideoError, match="does not exist"):
        extractor.extract(tmp_path / "missing.mp4")


def test_unknown_frame_count_has_bounded_deterministic_sampling(tmp_path, monkeypatch):
    path = tmp_path / "unknown.avi"
    path.touch()
    captures = []

    class Capture:
        def __init__(self, _):
            self.index = 0
            self.released = False
            captures.append(self)

        def isOpened(self):
            return True

        def get(self, _):
            return 0

        def read(self):
            self.index += 1
            return (
                (True, np.full((64, 64, 3), self.index, dtype=np.uint8))
                if self.index <= 20
                else (False, None)
            )

        def release(self):
            self.released = True

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    extractor = FrameExtractor()
    first = extractor.extract(path)
    assert first.shape[0] == 8
    np.testing.assert_array_equal(first, extractor.extract(path))
    assert all(capture.released for capture in captures)


def test_split_handles_small_datasets_without_frame_leakage():
    videos = [(Path(f"{label}-{i}.mp4"), label) for label in (0, 1) for i in range(3)]
    training, validation = split_videos(videos)
    assert len(training) == 4 and len(validation) == 2
    assert {y for _, y in training} == {0, 1}
    assert {y for _, y in validation} == {0, 1}
    assert not {p for p, _ in training} & {p for p, _ in validation}
    assert (training, validation) == split_videos(list(reversed(videos)))
    with pytest.raises(ValueError, match="2 readable"):
        split_videos([(Path("single.mp4"), 0)])


def test_video_discovery_filters_and_sorts(tmp_path):
    for name in ("b.MP4", "a.avi", "notes.txt"):
        (tmp_path / name).touch()
    (tmp_path / "folder.mp4").mkdir()
    assert [p.name for p in list_videos(tmp_path)] == ["a.avi", "b.MP4"]


@pytest.mark.parametrize("values", [[], [np.nan], [-0.1], [1.1], [[0.1, 0.9]]])
def test_aggregation_rejects_invalid_model_outputs(values):
    with pytest.raises(ValueError):
        aggregate_probabilities(values)


def test_top_three_aggregation():
    assert aggregate_probabilities([[0.1], [0.4], [0.8], [0.9]]) == pytest.approx(0.7)
    with pytest.raises(ValueError, match="different number"):
        aggregate_probabilities([0.2], expected_frames=3)
    with pytest.raises(ValueError, match="cannot exceed"):
        aggregate_probabilities([0.2, 0.8], top_k=3)
    with pytest.raises(ValueError, match="positive integer"):
        aggregate_probabilities([0.2, 0.8], top_k=1.5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"image_size": 16},
        {"frames_per_video": 0},
        {"min_frames": 9},
        {"top_k": 4},
        {"threshold": float("nan")},
        {"image_size": 128.0},
    ],
)
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        FrameConfig(**kwargs)


def test_model_config_round_trip_and_legacy_rejection(tmp_path):
    model = tmp_path / "model.keras"
    with pytest.raises(ValueError, match="must be retrained"):
        load_config(model)
    config = FrameConfig(image_size=64, frames_per_video=4)
    save_config(model, config)
    assert load_config(model) == config
    payload = json.loads(metadata_path(model).read_text())
    payload["preprocessing"] = "bgr"
    metadata_path(model).write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Unsupported"):
        load_config(model)


@pytest.mark.parametrize("configured", [None, "SSL_CERT_FILE", "SSL_CERT_DIR"])
def test_certificate_fallback_respects_existing_settings(monkeypatch, configured):
    import os
    import ssl

    import certifi

    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setenv("KERAS_HOME", "/custom/model-cache")
    monkeypatch.setattr(
        ssl, "get_default_verify_paths", lambda: SimpleNamespace(cafile=None, capath=None)
    )
    if configured:
        monkeypatch.setenv(configured, "/custom/certificates")
    configure_runtime()
    assert os.environ["KERAS_HOME"] == "/custom/model-cache"
    if configured:
        assert os.environ[configured] == "/custom/certificates"
        if configured == "SSL_CERT_DIR":
            assert "SSL_CERT_FILE" not in os.environ
    else:
        assert os.environ["SSL_CERT_FILE"] == certifi.where()


def test_pretrained_download_failure_is_actionable(monkeypatch):
    import train_model_fast as training

    def fail(**kwargs):
        raise Exception("URL fetch failure")

    fake_tf = SimpleNamespace(keras=SimpleNamespace(applications=SimpleNamespace(MobileNetV2=fail)))
    monkeypatch.setattr(training, "require_tensorflow", lambda: fake_tf)
    with pytest.raises(RuntimeError, match="internet access"):
        training.build_model(FrameConfig())


def test_prediction_needs_no_manifest_and_preserves_csv_order(video_factory, tmp_path):
    video_factory("z.avi")
    video_factory("a.avi")
    rows, fields = load_rows(tmp_path)
    assert [row["filename"] for row in rows] == ["a.avi", "z.avi"]
    assert fields == ["filename"]
    manifest = tmp_path / "input.csv"
    manifest.write_text("filename,id\nz.avi,2\na.avi,1\n", encoding="utf-8")
    rows, fields = load_rows(tmp_path, manifest)
    assert [row["filename"] for row in rows] == ["z.avi", "a.avi"]
    assert fields == ["filename", "id"]

    bom_manifest = tmp_path / "bom.csv"
    bom_manifest.write_text("\ufefffilename\nz.avi\n", encoding="utf-8")
    rows, fields = load_rows(tmp_path, bom_manifest)
    assert rows == [{"filename": "z.avi"}]
    assert fields == ["filename"]


@pytest.mark.parametrize(
    "content",
    [
        "name\na.avi\n",
        "filename,filename\na.avi,a.avi\n",
        "filename\n../escape.avi\n",
        "filename\n/absolute.avi\n",
        "filename,id\na.avi\n",
        "filename,id\na.avi,1,extra\n",
        "filename,id\n,1\n",
        "filename\n",
        'filename\n"clip.avi',
        'filename\n"clip.avi"extra\n',
        '"filename\n',
    ],
)
def test_bad_manifest_fails(tmp_path, content):
    manifest = tmp_path / "input.csv"
    manifest.write_text(content)
    with pytest.raises(ValueError):
        load_rows(tmp_path, manifest)


def test_unreadable_prediction_is_never_marked_real(tmp_path):
    class Model:
        def predict(self, *args, **kwargs):
            pytest.fail("Unreadable videos must never reach the model")

    rows = [{"filename": "missing.avi"}]
    extractor = FrameExtractor()
    with pytest.raises(VideoError):
        predict_rows(Model(), rows, tmp_path, extractor)
    results = predict_rows(Model(), rows, tmp_path, extractor, skip_errors=True)
    assert results[0]["label"] == results[0]["probability"] == ""
    assert results[0]["status"] == "error"


def test_failed_csv_write_preserves_previous_output(tmp_path):
    output = tmp_path / "submission.csv"
    output.write_text("previous results")

    def bad_rows():
        yield {"filename": "first.avi"}
        raise ValueError("write failed")

    with pytest.raises(ValueError):
        write_results(output, bad_rows(), ["filename"])
    assert output.read_text() == "previous results"
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize(
    "output_name", ["model.keras", "model.keras.json", "input.csv", "clip.avi"]
)
def test_prediction_refuses_to_overwrite_inputs(tmp_path, monkeypatch, output_name):
    import predict_fast as prediction

    model = tmp_path / "model.keras"
    model.write_bytes(b"existing model")
    save_config(model, FrameConfig())
    (tmp_path / "clip.avi").write_bytes(b"existing video")
    manifest = tmp_path / "input.csv"
    manifest.write_text("filename\nclip.avi\n", encoding="utf-8")
    original_files = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    def unexpected_tensorflow():
        pytest.fail("Output collisions must be rejected before loading the model")

    monkeypatch.setattr(prediction, "require_tensorflow", unexpected_tensorflow)
    args = prediction.parser().parse_args(
        [
            "--model",
            str(model),
            "--test-dir",
            str(tmp_path),
            "--input-csv",
            str(manifest),
            "--output",
            str(tmp_path / output_name),
        ]
    )
    with pytest.raises(ValueError, match="Output path must differ"):
        prediction.predict(args)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == original_files


@pytest.mark.parametrize("script", ["train_model_fast.py", "predict_fast.py"])
def test_cli_help_and_missing_inputs_are_clear(script, tmp_path):
    script_path = Path(__file__).resolve().parents[1] / script
    help_result = subprocess.run(
        [sys.executable, str(script_path), "--help"], cwd=tmp_path, text=True, capture_output=True
    )
    assert help_result.returncode == 0
    option = "--train-dir" if script.startswith("train") else "--model"
    result = subprocess.run(
        [sys.executable, str(script_path), option, str(tmp_path / "missing")],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1
    assert "Error:" in result.stderr and "Traceback" not in result.stderr


def test_real_training_save_reload_and_prediction(video_factory, tmp_path, monkeypatch):
    """Exercise actual TensorFlow training for two epochs without network downloads."""
    import predict_fast as prediction
    import train_model_fast as training

    for label, color in (("real", (0, 0, 255)), ("fake", (255, 0, 0))):
        for index in range(2):
            video_factory(f"train/{label}/{index}.avi", count=4, color=color)
    video_factory("test/clip.avi", count=4)
    model_path = tmp_path / "trained.keras"
    actual_build = training.build_model
    monkeypatch.setattr(training, "build_model", lambda config: actual_build(config, weights=None))
    training.train(
        training.parser().parse_args(
            [
                "--train-dir",
                str(tmp_path / "train"),
                "--model",
                str(model_path),
                "--image-size",
                "32",
                "--frames-per-video",
                "3",
                "--batch-size",
                "6",
                "--epochs",
                "2",
            ]
        )
    )
    assert model_path.is_file()
    assert metadata_path(model_path).is_file()
    report = json.loads(model_path.with_suffix(".metrics.json").read_text())
    assert len(report["validation_videos"]) == 2
    assert 0 <= report["video_validation_accuracy"] <= 1
    output = tmp_path / "result.csv"
    prediction.predict(
        prediction.parser().parse_args(
            [
                "--model",
                str(model_path),
                "--test-dir",
                str(tmp_path / "test"),
                "--output",
                str(output),
            ]
        )
    )
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["filename"] == "clip.avi"
    assert rows[0]["label"] in {"0", "1"}
    assert 0 <= float(rows[0]["probability"]) <= 1

    # Failing later predictions must preserve a completed submission.
    previous = output.read_bytes()
    manifest = tmp_path / "bad.csv"
    manifest.write_text("filename\nclip.avi\nmissing.avi\n")
    with pytest.raises(VideoError):
        prediction.predict(
            prediction.parser().parse_args(
                [
                    "--model",
                    str(model_path),
                    "--test-dir",
                    str(tmp_path / "test"),
                    "--input-csv",
                    str(manifest),
                    "--output",
                    str(output),
                ]
            )
        )
    assert output.read_bytes() == previous
