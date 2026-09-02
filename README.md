# KineSSM

**KineSSM: Multi-Scale Bidirectional State Space Learning with Body-Structure
Priors for Pose-Based Rehabilitation Analysis**.

This GitHub release provides a self-contained demonstration of the pretrained
UI-PRMD exercise-recognition model. The complete training experiments and
datasets are not included in this release.

## Overview

KineSSM is a compact state-space model for pose-based rehabilitation analysis.
It supports exercise recognition and per-exercise movement-quality regression
while handling datasets with different skeleton layouts. Instead of processing
every dataset-specific joint throughout the network, KineSSM first maps the
input skeleton to six shared body-part tokens and then models their motion at
multiple temporal resolutions with bidirectional Mamba blocks.

Pose-based rehabilitation data vary in both joint layout and sequence length.
KIMORE and EHE use 25-joint skeletons, whereas UI-PRMD uses 39 joints. KineSSM
resolves this difference before temporal modeling by combining a body-structure
prior with a multiscale state-space encoder:

```text
Pose sequence (B, T, J, C)
        |
Shared joint MLP + learned joint-position embeddings
        |
Dataset-specific local kinematic aggregation
        |
Mean pooling into 6 body parts
(head, torso, left/right arms, left/right legs)
        |
Bidirectional Mamba at T, T/2, and T/4 resolutions
        |
Fixed time-part mixing + multiscale feature fusion
        |
Global pooling
        |
Classification or quality-regression head
```

The model uses the full exercise repetition at inference time, allowing the
temporal encoder to scan each body-part trajectory in both forward and reverse
directions. The three temporal branches preserve short transitions while also
capturing slower movement phases. The architecture has approximately 1.52M
parameters under the paper configuration.

## Main Features

- **Body-structure prior:** embeds joints, adds local kinematic context, and
  converts 25- and 39-joint layouts into the same six semantic body parts.
- **Bidirectional state-space modeling:** applies separate forward and backward
  Mamba modules to each body-part trajectory.
- **Multiscale temporal pyramid:** processes sequences at full, half, and
  quarter temporal resolutions and fuses the aligned outputs.
- **Two rehabilitation tasks:** uses the same encoder design for multiclass
  exercise recognition and scalar action-quality assessment.
- **Compact architecture:** provides a lightweight alternative to dense
  temporal attention for pose-sequence analysis.

## Supported Tasks and Datasets

| Dataset | Skeleton input | Task | Classes / outputs |
| --- | --- | --- | --- |
| EHE | 25 joints, 6 channels | Exercise recognition | 6 exercise classes |
| KIMORE | 25 joints, 7 channels | Exercise recognition | 5 exercise classes |
| KIMORE | 25 joints, 7 channels | Quality regression | One score per exercise model |
| UI-PRMD | 39 joints, 3 channels | Exercise recognition | 10 exercise classes |
| UI-PRMD | 39 joints, 3 channels | Quality regression | One score per exercise model |

The input to the model is arranged as `(B, T, J, C)`, where `B` is the batch
size, `T` is the number of frames, `J` is the number of joints, and `C` is the
number of channels per joint. KIMORE uses position and orientation features;
UI-PRMD uses 3D positions; EHE combines position and angular features.

The datasets are not redistributed in this repository. Please obtain KIMORE,
UI-PRMD, and EHE according to the terms of their original publications.

## Public Release Structure

Only the following files are required for the published demonstration:

```text
KineSSM/
|-- README.md
`-- demo/
    |-- best.pt
    |-- demo.py
    |-- STMamba.py
    |-- requirements.txt
    `-- README.md
```

`demo/STMamba.py` contains the model definition used to create
`demo/best.pt`. The demo does not import code from any training experiment
directory.

## Paper Configuration

The reported training configuration uses AdamW with an initial learning rate of
`3e-4`, weight decay of `5e-4`, cosine annealing to `1e-5`, batch size 16,
gradient clipping at `2.0`, and at most 100 epochs. Classification uses
cross-entropy; regression uses `0.3 * SmoothL1 + 0.7 * L1`. The paper fixes the
main optimization seed at 42.

The full training code and preprocessing pipelines are outside this compact
GitHub demo release. The files under `demo/` are intended for inference with
the included UI-PRMD classification checkpoint.

## Demo

The `demo/` directory is a self-contained UI-PRMD ten-class recognition entry
point. It includes the checkpoint, model definition, inference script, and
dependency list.

From the repository root:

```bash
cd demo
pip install -r requirements.txt
python demo.py --input path/to/sample.npy
```

NumPy input may have shape `(T, 39, 3)`, `(3, T, 39)`, `(N, T, 39, 3)`, or
`(N, 3, T, 39)`. For batched input, use `--index` to select a sample. The
number of frames must be between 1 and 300.

Flattened UI-PRMD CSV files are also supported. Each row must contain one sample
flattened in `(3, T, 39)` order. Pass the frame count with `--frames`:

```bash
python demo.py --input path/to/Correct_data_S1.csv --frames 240
```

Use `--top-k` to change the number of printed predictions, `--device cpu` or
`--device cuda` to select the inference device, and `--weights` to use another
compatible checkpoint. See [`demo/README.md`](demo/README.md) for the complete
input specification and class mapping.

The demo does not apply additional normalization because the UI-PRMD
classification training pipeline uses the input values directly. UI-PRMD
samples are not included in this repository and must be obtained under the
dataset's original distribution terms.

## Paper Results

Under the evaluation protocols described in the paper, KineSSM reports:

| Task | Dataset | Metric | Result |
| --- | --- | --- | ---: |
| Recognition | EHE | Accuracy | 97.68% |
| Recognition | KIMORE | Accuracy | 94.94% |
| Recognition | UI-PRMD | Accuracy | 98.51% |
| Quality regression | KIMORE | Mean MAD / RMSE over 5 exercises | 0.102 / 0.182 |
| Quality regression | UI-PRMD | Mean MAD / RMSE over 10 exercises | 0.0124 / 0.0156 |

With 1.52M parameters and 3.76G FLOPs, the model provides a compact
accuracy-size trade-off. In the controlled KIMORE exercise-2 ablations,
removing six-part grouping increased MAD from 0.0832 to 0.1535, while bypassing
the temporal encoder increased MAD to 0.1748. Six body-part groups and three
temporal scales produced the lowest errors among the tested variants.

## Evaluation Scope

KIMORE and UI-PRMD results use fixed sample-level random splits with an 80/10/10
train/validation/test ratio. EHE uses the supplied five-fold protocol, holding
out one fold at a time. These experiments evaluate within-dataset performance
and do not establish subject-independent or cross-exercise generalization.
The KIMORE exercise-2 ablations use one seed and therefore do not provide
variance estimates. See the paper for the complete protocol, per-exercise
results, ablations, and limitations.

## Citation

Citation information will be added after publication. In the meantime, please
refer to the manuscript by its title:

> KineSSM: Multi-Scale Bidirectional State Space Learning with Body-Structure
> Priors for Pose-Based Rehabilitation Analysis.
