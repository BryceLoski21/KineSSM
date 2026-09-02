"""Run single-sample UI-PRMD exercise recognition with a trained KineSSM model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


NUM_JOINTS = 39
NUM_CHANNELS = 3
MAX_FRAMES = 300
NUM_CLASSES = 10

ACTION_NAMES = (
    "Deep squat",
    "Hurdle step",
    "Inline lunge",
    "Side lunge",
    "Sit to stand",
    "Standing active straight leg raise",
    "Standing shoulder abduction",
    "Standing shoulder extension",
    "Standing shoulder internal-external rotation",
    "Standing shoulder scaption",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run KineSSM UI-PRMD exercise recognition on one pose sample."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Input .npy or flattened .csv file.",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Sample index for batched NumPy or CSV input (default: 0).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Number of frames for flattened CSV input.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device (default: auto).",
    )
    parser.add_argument(
        "--top-k",
        dest="top_k",
        type=int,
        default=3,
        help="Number of predictions to print (default: 3).",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path(__file__).resolve().with_name("best.pt"),
        help="Checkpoint path (default: demo/best.pt).",
    )
    return parser.parse_args()


def resolve_device(name: str):
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available.")
    return torch.device(name)


def select_batch_sample(data: np.ndarray, index: int) -> np.ndarray:
    if index < 0 or index >= len(data):
        raise ValueError(
            f"Sample index {index} is out of range for {len(data)} available samples."
        )
    return np.asarray(data[index])


def convert_pose_shape(sample: np.ndarray) -> np.ndarray:
    """Convert one pose sample to (T, 39, 3)."""
    sample = np.asarray(sample, dtype=np.float32)

    if sample.ndim != 3:
        raise ValueError(
            "A single NumPy sample must have shape (T, 39, 3) or (3, T, 39); "
            f"received {sample.shape}."
        )

    if sample.shape[1] == NUM_JOINTS and sample.shape[2] == NUM_CHANNELS:
        pose = sample
    elif sample.shape[0] == NUM_CHANNELS and sample.shape[2] == NUM_JOINTS:
        pose = np.transpose(sample, (1, 2, 0))
    else:
        raise ValueError(
            "Expected one sample with shape (T, 39, 3) or (3, T, 39); "
            f"received {sample.shape}."
        )

    if pose.shape[0] < 1 or pose.shape[0] > MAX_FRAMES:
        raise ValueError(
            f"The number of frames must be between 1 and {MAX_FRAMES}; "
            f"received {pose.shape[0]}."
        )
    if not np.isfinite(pose).all():
        raise ValueError("The input pose contains NaN or infinite values.")

    return np.ascontiguousarray(pose, dtype=np.float32)


def load_pose(path: Path, index: int, frames: int | None) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".npy":
        data = np.load(path, allow_pickle=False)
        if data.ndim == 3:
            sample = data
        elif data.ndim == 4:
            sample = select_batch_sample(data, index)
        else:
            raise ValueError(
                "NumPy input must have shape (T, 39, 3), (3, T, 39), "
                "(N, T, 39, 3), or (N, 3, T, 39); "
                f"received {data.shape}."
            )
        return convert_pose_shape(sample)

    if suffix == ".csv":
        if frames is None:
            raise ValueError("--frames is required when reading flattened CSV input.")
        if frames < 1 or frames > MAX_FRAMES:
            raise ValueError(f"--frames must be between 1 and {MAX_FRAMES}.")

        data = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
        sample = select_batch_sample(data, index)
        expected_values = NUM_CHANNELS * frames * NUM_JOINTS
        if sample.size != expected_values:
            raise ValueError(
                f"CSV sample {index} contains {sample.size} values, but "
                f"--frames {frames} requires {expected_values} values."
            )
        sample = sample.reshape(NUM_CHANNELS, frames, NUM_JOINTS)
        return convert_pose_shape(sample)

    raise ValueError(f"Unsupported input format '{suffix}'. Use .npy or .csv.")


def load_model(weights_path: Path, device):
    import torch
    from STMamba import SpatialTemporalPoseMamba

    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

    model = SpatialTemporalPoseMamba(
        joint_num=NUM_JOINTS,
        in_channels=NUM_CHANNELS,
        embed_dim=128,
        max_frames=MAX_FRAMES,
        dropout=0.0,
        num_classes=NUM_CLASSES,
    ).to(device)

    checkpoint = torch.load(weights_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        raise TypeError("Checkpoint must contain a PyTorch state dict.")

    model.load_state_dict(state_dict)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1.")

    import torch

    device = resolve_device(args.device)
    pose = load_pose(args.input, args.index, args.frames)
    model = load_model(args.weights, device)

    input_tensor = torch.from_numpy(pose).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=-1)[0]

    top_k = min(args.top_k, NUM_CLASSES)
    scores, indices = torch.topk(probabilities, k=top_k)
    predicted_index = int(indices[0].item())

    print(f"Device: {device}")
    print(f"Input: {args.input} (shape={tuple(pose.shape)})")
    print(
        f"Prediction: class {predicted_index + 1} - "
        f"{ACTION_NAMES[predicted_index]} "
        f"(confidence={probabilities[predicted_index].item():.4f})"
    )
    print("Top predictions:")
    for rank, (score, index) in enumerate(zip(scores, indices), start=1):
        class_index = int(index.item())
        print(
            f"  {rank}. class {class_index + 1} - {ACTION_NAMES[class_index]} "
            f"({score.item():.4f})"
        )


if __name__ == "__main__":
    try:
        main()
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Error: missing dependency '{exc.name}'. Install PyTorch, "
            "mamba-ssm, and NumPy before running inference."
        ) from exc
    except (FileNotFoundError, TypeError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
