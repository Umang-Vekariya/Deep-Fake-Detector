# Deep Fake Detector

Train a MobileNetV2 classifier on labeled videos, then generate one fake score per
test video. Labels are **0 = real** and **1 = fake**.

## Setup

Use **Python 3.10–3.13**. If your default Python is 3.14, select Python 3.13
explicitly when creating the environment for these TensorFlow dependencies.

For a fresh checkout on macOS or Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, create the environment with `py -3.13 -m venv .venv` and activate it
with `.venv\Scripts\activate`. A CPU is sufficient; a GPU is optional.

The first training run downloads the ImageNet MobileNetV2 weights, cached in
`.cache/keras` unless `KERAS_HOME` is set. Internet access is required for that
download. TensorFlow installation details are available in
the [official guide](https://www.tensorflow.org/install/pip); available Python
wheels are listed on [TensorFlow's package page](https://pypi.org/project/tensorflow/).
If Python has no system certificate bundle, the scripts use `certifi` for verified
HTTPS downloads. An existing `SSL_CERT_FILE` or `SSL_CERT_DIR` setting is respected.

## Dataset

Place your files in this layout:

```text
Deepfake Detector/
├── train/
│   ├── real/       # real videos
│   └── fake/       # manipulated videos
├── test/           # videos to classify
├── train_model_fast.py
├── predict_fast.py
├── deepfake_utils.py
└── requirements.txt
```

Training needs **at least two readable videos per class**, with at least three
readable sampled frames in each video. This is the functional minimum, not enough
data to build a useful detector. Videos are discovered directly within each
folder; nested folders are not searched. Supported file extensions are `.mp4`,
`.avi`, `.mov`, `.mkv`, `.webm`, and `.m4v`; decoding also depends on the codec.

The repository does **not** include videos or a trained detection model.
`dataset-metadata.json` describes the original Kaggle dataset; it does not download
or supply the dataset. No CSV is required for training or directory prediction.
The real/fake folder names supply the training labels.

## Train

With `.venv` activated:

```bash
python train_model_fast.py
```

Defaults are 7 epochs, 128×128 images, up to 8 frames per video, and a 20%
validation split within each class. For example:

```bash
python train_model_fast.py --train-dir /path/to/train --epochs 10 --batch-size 32
```

The trainer checks videos first and reports files that cannot provide enough
frames. It splits the remaining videos before batching frames, preserving both
classes in training and validation. Frames from a single video stay in one split.
Keep related source videos, manipulated derivatives, and identities out of both
splits when preparing a rigorous evaluation; this automatic split does not group
related videos or identities.

Training streams batches instead of loading all videos into RAM. `--batch-size`
limits frames per batch and must be at least `--frames-per-video`. Whole videos
stay together, so batches can contain fewer frames than this limit.

ImageNet backbone weights and batch statistics stay frozen while the classifier
head learns. Validation loss is measured each epoch; early stopping restores the
best weights. A separate evaluation aggregates frame scores into video scores.

Outputs:

- `deepfake_fast.keras`: trained model.
- `deepfake_fast.keras.json`: preprocessing, sampling, threshold, and label settings.
- `deepfake_fast.metrics.json`: video validation accuracy, split membership, and skipped files.

Keep the model and its `.keras.json` configuration together. Models produced by
the original BGR preprocessing must be retrained for this version. Use
`python train_model_fast.py --help` to see all settings.

## Predict

Put videos in `test/`, then run:

```bash
python predict_fast.py
```

This writes `submission.csv` with `filename`, `label`, and `probability` columns,
sorted by filename. Probability is the mean of the highest three frame fake
scores; a score of at least 0.5 is labeled fake by default. Settings come from the
saved model configuration. These scores are model outputs, not calibrated
confidence estimates or proof that a video is authentic or manipulated.

To supply a manifest and preserve its row order and extra columns:

```bash
python predict_fast.py --input-csv test_public.csv
```

The manifest needs a `filename` column. Filenames must be relative to `--test-dir`
and remain within that directory. Missing files and unreadable videos stop the
run with an error; malformed CSV quoting is rejected before any model work starts;
an existing output is preserved. To process the rest instead:

```bash
python predict_fast.py --skip-errors
```

That option adds `status` and `error` columns and leaves `label` and `probability`
blank for failed videos. Unreadable videos are never silently classified as real.
Such a CSV needs those errors resolved before use as a competition submission.

Custom locations:

```bash
python predict_fast.py --test-dir /path/to/videos --model /path/to/model.keras --output results.csv
```

Default paths are relative to the script directory, so invoking the scripts from
another working directory is supported. Explicit relative paths are resolved from
your current working directory. Both scripts show usage with `--help` and can be
imported without training, loading a model, or reading a dataset.

## Video processing

Training, validation, and prediction share deterministic sampling and processing:

1. Sample distinct positions spread across the video. Containers without a frame
   count use deterministic reservoir sampling with bounded memory.
2. Detect faces with OpenCV's bundled Haar cascade and crop the largest face.
   If detection fails, use the full frame.
3. Convert OpenCV's BGR pixels to RGB, resize, and scale pixels to `[-1, 1]`,
   as expected by [MobileNetV2](https://keras.io/api/applications/mobilenet/mobilenet_models/).
4. Require at least the configured number of sampled frames; release the video
   handle even if decoding fails.

Sparse sampling and a basic face detector can miss subtle or localized edits.
Actual detection performance must be measured on representative held-out videos.

## Development checks

```bash
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

Tests generate tiny local videos. The integration test runs two training epochs
with randomly initialized MobileNetV2 weights, saves and reloads the model, and
writes predictions. It requires no dataset download or ImageNet download and
checks the workflow rather than detection quality. GitHub Actions runs these
checks on Python 3.11 and 3.13.

Large datasets, model files, local environments, and generated submissions are
excluded by `.gitignore`.

## Authors

- Umang Nagaji Vekariya
- Harshit Sharma Thakur
