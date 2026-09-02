# KineSSM Demo

This directory is a self-contained UI-PRMD ten-class exercise-recognition
demo. It includes the model definition, pretrained checkpoint, inference
script, and dependency list; it does not require any of the training
directories from the full research repository.

## Contents

- `best.pt`: pretrained UI-PRMD classification checkpoint.
- `STMamba.py`: model definition used by the checkpoint.
- `demo.py`: command-line inference entry point.
- `requirements.txt`: Python dependencies for the demo.

The model uses 39 joints, 3 channels, a 128-dimensional embedding, 10 output
classes, and a maximum sequence length of 300 frames. The demo does not apply
additional normalization because the UI-PRMD classification training pipeline
uses the input values directly.

## Installation

Run the demo in a Linux or WSL environment with a PyTorch build compatible with
your CUDA installation. From this directory, install the listed dependencies:

```bash
pip install -r requirements.txt
```

Native Windows support for `mamba-ssm` may be limited. The model implementation
imports `mamba_ssm`, so PyTorch, `mamba-ssm`, and their compatible CUDA runtime
must be installed before inference.

## Input Formats

NumPy input accepts one sample or a batch with any of these shapes:

```text
(T, 39, 3)
(3, T, 39)
(N, T, 39, 3)
(N, 3, T, 39)
```

For a batch, `--index` selects the sample to classify. The number of frames
must be between 1 and 300.

The repository's flattened UI-PRMD CSV files are also supported. Each row must
contain one sample flattened in `(3, T, 39)` order. Pass the corresponding frame
count with `--frames`.

## Usage

From the repository root:

```bash
cd demo
pip install -r requirements.txt
python demo.py --input path/to/sample.npy
```

For a batched NumPy file:

```bash
python demo.py --input path/to/samples.npy --index 2 --top-k 5
```

For a flattened UI-PRMD CSV file, use the frame count associated with that
file. For example, `Correct_data_S1.csv` uses 240 frames in the published
preprocessing configuration:

```bash
python demo.py \
  --input path/to/Correct_data_S1.csv \
  --frames 240 \
  --index 0
```

To select another compatible checkpoint or device:

```bash
python demo.py \
  --input path/to/sample.npy \
  --weights path/to/best.pt \
  --device cuda \
  --top-k 3
```

The output includes the one-based class number, exercise name, model
confidence, and requested Top-k predictions.

## Class Names

1. Deep squat
2. Hurdle step
3. Inline lunge
4. Side lunge
5. Sit to stand
6. Standing active straight leg raise
7. Standing shoulder abduction
8. Standing shoulder extension
9. Standing shoulder internal-external rotation
10. Standing shoulder scaption

UI-PRMD samples are not included in this repository. Use data obtained under
the dataset's original distribution terms.
