"""Evaluate a recurrent neural SSR Teacher or Student on held-out sequences."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

try:
    from .dataset import (
        INPUT_CHANNEL_NAMES,
        SsrSequenceDataset,
        discover_sequence_directories,
        is_recurrent_sequence_directory,
    )
    from .losses import (
        MaskedL1Loss,
        PaperSpatialLoss,
        TemporalSmapeLoss,
        masked_l1_loss,
    )
    from .model import (
        checkpoint_architecture,
        checkpoint_normalization,
        create_student_unet,
        create_teacher_unet,
    )
    from .train_sequence_overfit import _save_frame_preview, _unroll_sequence
except ImportError:
    from dataset import (  # type: ignore[no-redef]
        INPUT_CHANNEL_NAMES,
        SsrSequenceDataset,
        discover_sequence_directories,
        is_recurrent_sequence_directory,
    )
    from losses import (  # type: ignore[no-redef]
        MaskedL1Loss,
        PaperSpatialLoss,
        TemporalSmapeLoss,
        masked_l1_loss,
    )
    from model import (  # type: ignore[no-redef]
        checkpoint_architecture,
        checkpoint_normalization,
        create_student_unet,
        create_teacher_unet,
    )
    from train_sequence_overfit import (  # type: ignore[no-redef]
        _save_frame_preview,
        _unroll_sequence,
    )


METRIC_NAMES = (
    "loss",
    "spatial_loss",
    "temporal_loss",
    "ms_ssim_loss",
    "vgg_loss",
    "prediction_masked_l1",
    "raw_ssr_masked_l1",
    "prediction_masked_luminance",
    "target_masked_luminance",
    "prediction_masked_chroma",
    "target_masked_chroma",
    "prediction_target_hue_cosine",
    "raw_target_hue_cosine",
    "raw_supported_target_hue_cosine",
    "raw_color_evidence_fraction",
    "prediction_hue_concentration",
    "target_hue_concentration",
    "mask_fraction",
    "evaluation_ms_per_clip",
    "evaluation_ms_per_frame",
)


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _checkpoint_argument(
    checkpoint: dict[str, Any],
    name: str,
    fallback: Any,
) -> Any:
    return checkpoint.get("arguments", {}).get(name, fallback)


def _move_sample_to_device(
    sample: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in sample.items()
    }


def _sequence_key(sequence_directory: str | Path, dataset_root: Path) -> str:
    sequence = Path(sequence_directory).resolve()
    try:
        relative = sequence.relative_to(dataset_root)
        return relative.as_posix() or sequence.name
    except ValueError:
        return sequence.name


def _safe_directory_name(value: str) -> str:
    return value.replace("/", "__").replace("\\", "__").replace(":", "_")


def _mean_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    if not records:
        return {name: 0.0 for name in METRIC_NAMES}
    return {
        name: sum(float(record[name]) for record in records) / len(records)
        for name in METRIC_NAMES
    }


def _add_improvement(metrics: dict[str, float]) -> dict[str, float]:
    raw_l1 = metrics["raw_ssr_masked_l1"]
    prediction_l1 = metrics["prediction_masked_l1"]
    metrics["masked_l1_improvement"] = raw_l1 - prediction_l1
    metrics["masked_l1_improvement_ratio"] = (
        1.0 - prediction_l1 / raw_l1 if raw_l1 > 1e-8 else 0.0
    )
    if "target_masked_luminance" in metrics:
        target_luminance = metrics["target_masked_luminance"]
        metrics["luminance_retention_ratio"] = (
            metrics["prediction_masked_luminance"] / target_luminance
            if target_luminance > 1e-8
            else 0.0
        )
    if "target_masked_chroma" in metrics:
        target_chroma = metrics["target_masked_chroma"]
        metrics["chroma_retention_ratio"] = (
            metrics["prediction_masked_chroma"] / target_chroma
            if target_chroma > 1e-8
            else 0.0
        )
    return metrics


def _mean_l1_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    names = (
        "prediction_masked_l1",
        "raw_ssr_masked_l1",
        "prediction_masked_luminance",
        "target_masked_luminance",
        "prediction_masked_chroma",
        "target_masked_chroma",
        "prediction_target_hue_cosine",
        "raw_target_hue_cosine",
        "raw_supported_target_hue_cosine",
        "raw_color_evidence_fraction",
        "prediction_hue_concentration",
        "target_hue_concentration",
    )
    metrics = {
        name: (
            sum(float(record[name]) for record in records) / len(records)
            if records
            else 0.0
        )
        for name in names
    }
    return _add_improvement(metrics)


def _hierarchy_key(sequence_key: str, depth: int) -> str:
    parts = [part for part in sequence_key.replace("\\", "/").split("/") if part]
    if not parts:
        return "__root__"
    if depth == 1:
        return parts[0]
    if len(parts) >= depth + 1:
        return "/".join(parts[:depth])
    return f"{parts[0]}/__root__"


def _frame_position_bucket(frame_index: int, frame_count: int) -> str:
    if frame_index == 0:
        return "initial"
    if frame_index >= max(1, frame_count - 2):
        return "late"
    return "middle"


def _frame_hue_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    raw: torch.Tensor,
    scalar_mask: torch.Tensor,
    *,
    minimum_target_chroma: float = 0.01,
    epsilon: float = 1e-4,
) -> dict[str, list[float]]:
    """Measure hue correctness separately from chroma magnitude."""

    def opponent(value: torch.Tensor) -> torch.Tensor:
        red, green, blue = value.unbind(dim=1)
        return torch.stack(
            (
                0.5 * (red - blue),
                0.5 * green - 0.25 * (red + blue),
            ),
            dim=1,
        )

    target_chroma = opponent(target)
    prediction_chroma = opponent(prediction)
    raw_chroma = opponent(raw)
    target_magnitude = target_chroma.square().sum(dim=1).sqrt()
    raw_magnitude = raw_chroma.square().sum(dim=1).sqrt()

    def unit(value: torch.Tensor) -> torch.Tensor:
        magnitude = value.square().sum(dim=1, keepdim=True).sqrt()
        return value / magnitude.clamp_min(epsilon)

    target_unit = unit(target_chroma)
    prediction_unit = unit(prediction_chroma)
    raw_unit = unit(raw_chroma)
    weight = (
        scalar_mask
        * (target_magnitude >= minimum_target_chroma).to(scalar_mask.dtype)
        * target_magnitude
    )

    result = {
        "prediction_target_hue_cosine": [],
        "raw_target_hue_cosine": [],
        "raw_supported_target_hue_cosine": [],
        "raw_color_evidence_fraction": [],
        "prediction_hue_concentration": [],
        "target_hue_concentration": [],
    }
    for index in range(prediction.shape[0]):
        denominator = weight[index].sum().clamp_min(epsilon)
        prediction_cosine = (
            (prediction_unit[index] * target_unit[index]).sum(dim=0)
            * weight[index]
        ).sum() / denominator
        raw_cosine = (
            (raw_unit[index] * target_unit[index]).sum(dim=0)
            * weight[index]
        ).sum() / denominator
        raw_support = (raw_magnitude[index] >= minimum_target_chroma).to(
            weight.dtype
        )
        supported_weight = weight[index] * raw_support
        supported_denominator = supported_weight.sum().clamp_min(epsilon)
        supported_raw_cosine = (
            (raw_unit[index] * target_unit[index]).sum(dim=0)
            * supported_weight
        ).sum() / supported_denominator
        prediction_mean_direction = (
            prediction_unit[index] * weight[index].unsqueeze(0)
        ).sum(dim=(1, 2)) / denominator
        target_mean_direction = (
            target_unit[index] * weight[index].unsqueeze(0)
        ).sum(dim=(1, 2)) / denominator
        result["prediction_target_hue_cosine"].append(
            float(prediction_cosine.item())
        )
        result["raw_target_hue_cosine"].append(float(raw_cosine.item()))
        result["raw_supported_target_hue_cosine"].append(
            float(supported_raw_cosine.item())
        )
        result["raw_color_evidence_fraction"].append(
            float((supported_weight.sum() / denominator).item())
        )
        result["prediction_hue_concentration"].append(
            float(prediction_mean_direction.norm().item())
        )
        result["target_hue_concentration"].append(
            float(target_mean_direction.norm().item())
        )
    return result


def _target_luminance_bucket(
    luminance: float,
    dark_threshold: float,
    bright_threshold: float,
) -> str:
    if luminance < dark_threshold:
        return "dark"
    if luminance >= bright_threshold:
        return "bright"
    return "medium"


def _aggregate_clip_records(
    records: list[dict[str, Any]],
    key_function: Any,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[str(key_function(record))].append(record)
    return {
        name: {
            "clip_count": len(group_records),
            "metrics": _add_improvement(_mean_metrics(group_records)),
        }
        for name, group_records in sorted(groups.items())
    }


def _aggregate_frame_records(
    records: list[dict[str, Any]],
    key: str,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[str(record[key])].append(record)
    return {
        name: {
            "frame_count": len(group_records),
            "metrics": _mean_l1_metrics(group_records),
        }
        for name, group_records in sorted(groups.items())
    }


def _create_spatial_loss(
    checkpoint: dict[str, Any],
    spatial_loss_name: str,
    device: torch.device,
    vgg_weights: Path | None,
    vgg_download_directory: Path | None,
) -> torch.nn.Module:
    if spatial_loss_name == "l1":
        return MaskedL1Loss()
    return PaperSpatialLoss(
        ms_ssim_weight=float(
            _checkpoint_argument(checkpoint, "ms_ssim_weight", 0.9)
        ),
        vgg_weight=float(_checkpoint_argument(checkpoint, "vgg_weight", 0.1)),
        masked_l1_weight=float(
            _checkpoint_argument(checkpoint, "masked_l1_weight", 0.0)
        ),
        masked_chroma_weight=float(
            _checkpoint_argument(checkpoint, "masked_chroma_weight", 0.0)
        ),
        masked_chroma_direction_weight=float(
            _checkpoint_argument(
                checkpoint,
                "masked_chroma_direction_weight",
                0.0,
            )
        ),
        target_chroma_gain=float(
            _checkpoint_argument(checkpoint, "target_chroma_gain", 0.0)
        ),
        vgg_weights_path=vgg_weights,
        vgg_download_directory=vgg_download_directory,
    ).to(device)


def _save_previews(
    output_directory: Path,
    sample: dict[str, Any],
    predictions: list[torch.Tensor],
    recurrent_inputs: list[torch.Tensor],
    frame_l1_values: list[float],
    *,
    frame_stride: int,
) -> None:
    for frame_index in range(0, len(predictions), frame_stride):
        _save_frame_preview(
            output_directory / f"frame_{frame_index:04d}.png",
            current=sample["current"][frame_index],
            target=sample["target"][frame_index],
            mask=sample["mask"][frame_index],
            recurrent_input=recurrent_inputs[frame_index][0],
            prediction=predictions[frame_index][0],
            frame_index=frame_index,
            frame_loss=frame_l1_values[frame_index],
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained recurrent SSR Teacher or Student"
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--output-directory", type=Path, default=None)
    parser.add_argument("--clip-length", type=int, default=None)
    parser.add_argument("--clip-stride", type=int, default=None)
    parser.add_argument("--crop-size", type=int, default=None)
    parser.add_argument(
        "--crop-width",
        type=int,
        default=None,
        help="Rectangular output crop width; use together with --crop-height",
    )
    parser.add_argument(
        "--crop-height",
        type=int,
        default=None,
        help="Rectangular output crop height; use together with --crop-width",
    )
    parser.add_argument(
        "--deployment-scale-probability",
        type=float,
        default=None,
        help="Override checkpoint deployment-scale sampling probability",
    )
    parser.add_argument(
        "--deployment-scale-factor",
        type=int,
        default=None,
        help="Override checkpoint deployment source-crop scale",
    )
    parser.add_argument("--minimum-mask-fraction", type=float, default=None)
    parser.add_argument(
        "--spatial-loss",
        choices=("checkpoint", "paper", "l1"),
        default="checkpoint",
    )
    parser.add_argument("--spatial-weight", type=float, default=None)
    parser.add_argument("--temporal-weight", type=float, default=None)
    parser.add_argument("--temporal-epsilon", type=float, default=None)
    parser.add_argument("--vgg-weights", type=Path, default=None)
    parser.add_argument(
        "--vgg-download-directory",
        type=Path,
        default=None,
        help="VGG19 cache directory (default: persistent PyTorch hub cache)",
    )
    parser.add_argument(
        "--preview-clips",
        type=int,
        default=3,
        help="Number of deterministic clips to render; zero disables previews",
    )
    parser.add_argument("--preview-frame-stride", type=int, default=1)
    parser.add_argument(
        "--maximum-clips",
        type=int,
        default=0,
        help="Evaluate at most this many clips; zero evaluates all clips",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--dark-luminance-threshold",
        type=float,
        default=0.05,
        help="Upper masked Reinhard-domain GT luminance for the dark bucket",
    )
    parser.add_argument(
        "--bright-luminance-threshold",
        type=float,
        default=0.20,
        help="Lower masked Reinhard-domain GT luminance for the bright bucket",
    )
    parser.add_argument("--device", default="auto")
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true")
    amp_group.add_argument("--no-amp", dest="amp", action="store_false")
    parser.set_defaults(amp=None)
    return parser.parse_args()


def _validate_arguments(arguments: argparse.Namespace) -> None:
    if not arguments.checkpoint.is_file():
        raise FileNotFoundError(arguments.checkpoint)
    if not arguments.dataset_root.exists():
        raise FileNotFoundError(arguments.dataset_root)
    for name in ("clip_length", "clip_stride", "crop_size", "crop_width", "crop_height"):
        value = getattr(arguments, name)
        if value is not None and value <= 0:
            raise ValueError(f"{name.replace('_', '-')} must be positive")
    rectangular_crop = (
        arguments.crop_width is not None,
        arguments.crop_height is not None,
    )
    if rectangular_crop[0] != rectangular_crop[1]:
        raise ValueError("crop-width and crop-height must be provided together")
    if arguments.crop_size is not None and rectangular_crop[0]:
        raise ValueError("crop-size cannot be combined with crop-width/crop-height")
    if (
        arguments.deployment_scale_probability is not None
        and not 0.0 <= arguments.deployment_scale_probability <= 1.0
    ):
        raise ValueError("deployment-scale-probability must be in [0,1]")
    if (
        arguments.deployment_scale_factor is not None
        and arguments.deployment_scale_factor < 1
    ):
        raise ValueError("deployment-scale-factor must be at least one")
    if arguments.preview_clips < 0 or arguments.maximum_clips < 0:
        raise ValueError("preview-clips and maximum-clips must be non-negative")
    if arguments.preview_frame_stride <= 0:
        raise ValueError("preview-frame-stride must be positive")
    if arguments.dark_luminance_threshold < 0.0:
        raise ValueError("dark-luminance-threshold must be non-negative")
    if arguments.bright_luminance_threshold <= arguments.dark_luminance_threshold:
        raise ValueError(
            "bright-luminance-threshold must exceed dark-luminance-threshold"
        )
    if (
        arguments.minimum_mask_fraction is not None
        and not 0.0 <= arguments.minimum_mask_fraction <= 1.0
    ):
        raise ValueError("minimum-mask-fraction must be in [0,1]")
    if arguments.vgg_weights is not None and not arguments.vgg_weights.is_file():
        raise FileNotFoundError(arguments.vgg_weights)
    for name in ("spatial_weight", "temporal_weight"):
        value = getattr(arguments, name)
        if value is not None and value < 0.0:
            raise ValueError(f"{name.replace('_', '-')} must be non-negative")
    if arguments.temporal_epsilon is not None and arguments.temporal_epsilon <= 0.0:
        raise ValueError("temporal-epsilon must be positive")


def main() -> None:
    arguments = parse_arguments()
    _validate_arguments(arguments)
    device = _select_device(arguments.device)
    checkpoint_path = arguments.checkpoint.resolve()
    dataset_root = arguments.dataset_root.resolve()
    # Resumable checkpoints also contain optimizer state, which evaluation does
    # not need on the GPU.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_kind = str(checkpoint.get("model", ""))
    if model_kind not in ("teacher", "student"):
        raise ValueError(f"Checkpoint is not a Teacher or Student: {checkpoint_path}")
    if tuple(checkpoint.get("input_channel_names", ())) != INPUT_CHANNEL_NAMES:
        raise ValueError("Checkpoint input channels do not match the current dataset")

    clip_length = arguments.clip_length or int(
        _checkpoint_argument(checkpoint, "clip_length", 10)
    )
    clip_stride = arguments.clip_stride or int(
        _checkpoint_argument(checkpoint, "clip_stride", 1)
    )
    crop_size: int | tuple[int, int]
    if arguments.crop_width is not None:
        crop_size = (arguments.crop_height, arguments.crop_width)
    else:
        crop_size = arguments.crop_size or int(
            _checkpoint_argument(checkpoint, "crop_size", 256)
        )
    deployment_scale_probability = (
        arguments.deployment_scale_probability
        if arguments.deployment_scale_probability is not None
        else float(
            _checkpoint_argument(checkpoint, "deployment_scale_probability", 0.0)
        )
    )
    deployment_scale_factor = (
        arguments.deployment_scale_factor
        if arguments.deployment_scale_factor is not None
        else int(_checkpoint_argument(checkpoint, "deployment_scale_factor", 4))
    )
    minimum_mask_fraction = (
        arguments.minimum_mask_fraction
        if arguments.minimum_mask_fraction is not None
        else float(_checkpoint_argument(checkpoint, "minimum_mask_fraction", 0.01))
    )
    seed = arguments.seed
    if seed is None:
        seed = int(_checkpoint_argument(checkpoint, "seed", 7)) + 1
    spatial_loss_name = arguments.spatial_loss
    if spatial_loss_name == "checkpoint":
        spatial_loss_name = str(
            _checkpoint_argument(checkpoint, "spatial_loss", "paper")
        )
    spatial_weight = (
        arguments.spatial_weight
        if arguments.spatial_weight is not None
        else float(_checkpoint_argument(checkpoint, "spatial_weight", 0.9))
    )
    temporal_weight = (
        arguments.temporal_weight
        if arguments.temporal_weight is not None
        else float(_checkpoint_argument(checkpoint, "temporal_weight", 0.1))
    )
    temporal_epsilon = (
        arguments.temporal_epsilon
        if arguments.temporal_epsilon is not None
        else float(_checkpoint_argument(checkpoint, "temporal_epsilon", 1e-3))
    )
    requested_amp = arguments.amp
    if requested_amp is None:
        requested_amp = bool(_checkpoint_argument(checkpoint, "amp", False))
    amp_enabled = bool(requested_amp and device.type == "cuda")
    output_directory = (
        arguments.output_directory.resolve()
        if arguments.output_directory is not None
        else checkpoint_path.parent / f"evaluation_{dataset_root.name}"
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    sequences = [
        path
        for path in discover_sequence_directories(dataset_root)
        if is_recurrent_sequence_directory(path)
    ]
    if not sequences:
        raise ValueError(f"No recurrent SSR sequences found below {dataset_root}")
    dataset = SsrSequenceDataset(
        sequences,
        clip_length=clip_length,
        clip_stride=clip_stride,
        crop_size=crop_size,
        minimum_mask_fraction=minimum_mask_fraction,
        deployment_scale_probability=deployment_scale_probability,
        deployment_scale_factor=deployment_scale_factor,
        seed=seed,
        random_crop_each_access=False,
    )
    clip_count = len(dataset)
    if arguments.maximum_clips > 0:
        clip_count = min(clip_count, arguments.maximum_clips)
    if clip_count == 0:
        raise ValueError(
            f"No {clip_length}-frame clips were found below {dataset_root}"
        )

    output_mode = str(_checkpoint_argument(checkpoint, "output_mode", "direct"))
    architecture = checkpoint_architecture(checkpoint)
    normalization = checkpoint_normalization(checkpoint)
    if model_kind == "teacher":
        model = create_teacher_unet(
            int(checkpoint["base_channels"]),
            architecture=architecture,
            normalization=normalization,
            output_mode=output_mode,
        ).to(device)
    else:
        if output_mode != "direct":
            raise ValueError("Student checkpoints currently require direct output mode")
        model = create_student_unet(
            int(checkpoint["base_channels"]),
            architecture=architecture,
            normalization=normalization,
        ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    spatial_loss = _create_spatial_loss(
        checkpoint,
        spatial_loss_name,
        device,
        arguments.vgg_weights,
        arguments.vgg_download_directory,
    )
    spatial_loss.eval()
    temporal_loss = TemporalSmapeLoss(temporal_epsilon)

    checkpoint_train_sequences = {
        str(Path(path).resolve()) for path in checkpoint.get("train_sequences", [])
    }
    evaluation_sequences = {str(path.resolve()) for path in sequences}
    overlaps = sorted(checkpoint_train_sequences & evaluation_sequences)

    print(
        f"{model_kind.title()} evaluation: device={device}, amp={amp_enabled}, "
        f"sequences={len(sequences)}, clips={clip_count}, crop={crop_size}, "
        f"deployment_scale={deployment_scale_probability:.0%}x{deployment_scale_factor}"
    )
    if overlaps:
        print(
            "WARNING: evaluation includes sequences recorded in the checkpoint "
            "training split; reported metrics are not independent validation metrics."
        )

    clip_records: list[dict[str, Any]] = []
    frame_records: list[dict[str, Any]] = []
    sequence_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    clips_path = output_directory / "clips.jsonl"
    with clips_path.open("w", encoding="utf-8") as clips_stream:
        with torch.inference_mode():
            for clip_index in range(clip_count):
                sample = _move_sample_to_device(dataset[clip_index], device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start_time = time.perf_counter()
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    result = _unroll_sequence(
                        model,
                        spatial_loss,
                        temporal_loss,
                        sample,
                        spatial_weight=spatial_weight,
                        temporal_weight=temporal_weight,
                    )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                (
                    total,
                    spatial,
                    temporal,
                    ms_ssim,
                    vgg,
                    predictions,
                    recurrent_inputs,
                    _,
                ) = result
                target = sample["target"]
                mask = sample["mask"]
                prediction_sequence = torch.cat(predictions, dim=0).float()
                target_float = target.float()
                mask_float = mask.float()
                raw_sequence = sample["current"][:, 0:3].float()
                frame_prediction_l1 = [
                    float(
                        masked_l1_loss(
                            prediction_sequence[index : index + 1],
                            target_float[index : index + 1],
                            mask_float[index : index + 1],
                        ).item()
                    )
                    for index in range(prediction_sequence.shape[0])
                ]
                frame_raw_l1 = [
                    float(
                        masked_l1_loss(
                            raw_sequence[index : index + 1],
                            target_float[index : index + 1],
                            mask_float[index : index + 1],
                        ).item()
                    )
                    for index in range(prediction_sequence.shape[0])
                ]
                target_luminance = (
                    target_float[:, 0] * 0.2126
                    + target_float[:, 1] * 0.7152
                    + target_float[:, 2] * 0.0722
                )
                prediction_luminance = (
                    prediction_sequence[:, 0] * 0.2126
                    + prediction_sequence[:, 1] * 0.7152
                    + prediction_sequence[:, 2] * 0.0722
                )
                target_chroma = torch.std(
                    target_float,
                    dim=1,
                    unbiased=False,
                )
                prediction_chroma = torch.std(
                    prediction_sequence,
                    dim=1,
                    unbiased=False,
                )
                scalar_mask = mask_float[:, 0]
                def frame_masked_means(value: torch.Tensor) -> list[float]:
                    return [
                        float(
                            (
                                (value[index] * scalar_mask[index]).sum()
                                / scalar_mask[index].sum().clamp_min(1.0)
                            ).item()
                        )
                        for index in range(prediction_sequence.shape[0])
                    ]

                frame_target_luminance = [
                    float(
                        (
                            (target_luminance[index] * scalar_mask[index]).sum()
                            / scalar_mask[index].sum().clamp_min(1.0)
                        ).item()
                    )
                    for index in range(prediction_sequence.shape[0])
                ]
                frame_prediction_luminance = frame_masked_means(
                    prediction_luminance
                )
                frame_target_chroma = frame_masked_means(target_chroma)
                frame_prediction_chroma = frame_masked_means(prediction_chroma)
                frame_hue = _frame_hue_metrics(
                    prediction_sequence,
                    target_float,
                    raw_sequence,
                    scalar_mask,
                )
                prediction_l1 = sum(frame_prediction_l1) / len(frame_prediction_l1)
                raw_l1 = float(
                    masked_l1_loss(
                        raw_sequence,
                        target_float,
                        mask_float,
                    ).item()
                )
                values = (total, spatial, temporal, ms_ssim, vgg)
                if not all(bool(torch.isfinite(value).all().item()) for value in values):
                    raise FloatingPointError(
                        f"Non-finite evaluation loss in clip {clip_index}"
                    )
                sequence_key = _sequence_key(sample["sequence_directory"], dataset_root)
                average_target_luminance = (
                    sum(frame_target_luminance) / len(frame_target_luminance)
                )
                average_prediction_luminance = (
                    sum(frame_prediction_luminance)
                    / len(frame_prediction_luminance)
                )
                average_target_chroma = (
                    sum(frame_target_chroma) / len(frame_target_chroma)
                )
                average_prediction_chroma = (
                    sum(frame_prediction_chroma)
                    / len(frame_prediction_chroma)
                )
                average_hue = {
                    name: sum(values) / len(values)
                    for name, values in frame_hue.items()
                }
                luminance_bucket = _target_luminance_bucket(
                    average_target_luminance,
                    arguments.dark_luminance_threshold,
                    arguments.bright_luminance_threshold,
                )
                record: dict[str, Any] = {
                    "clip_index": clip_index,
                    "sequence": sequence_key,
                    "sequence_directory": sample["sequence_directory"],
                    "start_frame": int(sample["start_frame"]),
                    "crop_origin": [int(value) for value in sample["crop_origin"]],
                    "frame_directories": sample["frame_directories"],
                    "loss": float(total.item()),
                    "spatial_loss": float(spatial.item()),
                    "temporal_loss": float(temporal.item()),
                    "ms_ssim_loss": float(ms_ssim.item()),
                    "vgg_loss": float(vgg.item()),
                    "prediction_masked_l1": prediction_l1,
                    "raw_ssr_masked_l1": raw_l1,
                    "prediction_masked_luminance": average_prediction_luminance,
                    "target_masked_luminance": average_target_luminance,
                    "prediction_masked_chroma": average_prediction_chroma,
                    "target_masked_chroma": average_target_chroma,
                    **average_hue,
                    "target_luminance_bucket": luminance_bucket,
                    "mask_fraction": float(mask_float.mean().item()),
                    "evaluation_ms_per_clip": elapsed_ms,
                    "evaluation_ms_per_frame": elapsed_ms / prediction_sequence.shape[0],
                    "frame_prediction_masked_l1": frame_prediction_l1,
                    "frame_raw_ssr_masked_l1": frame_raw_l1,
                    "frame_target_masked_luminance": frame_target_luminance,
                    "frame_prediction_masked_luminance": frame_prediction_luminance,
                    "frame_prediction_masked_chroma": frame_prediction_chroma,
                    "frame_target_masked_chroma": frame_target_chroma,
                    **{
                        f"frame_{name}": values
                        for name, values in frame_hue.items()
                    },
                }
                _add_improvement(record)
                clip_records.append(record)
                sequence_records[sequence_key].append(record)
                for frame_index in range(prediction_sequence.shape[0]):
                    frame_records.append(
                        {
                            "sequence": sequence_key,
                            "frame_index": frame_index,
                            "frame_position": _frame_position_bucket(
                                frame_index,
                                prediction_sequence.shape[0],
                            ),
                            "target_luminance_bucket": _target_luminance_bucket(
                                frame_target_luminance[frame_index],
                                arguments.dark_luminance_threshold,
                                arguments.bright_luminance_threshold,
                            ),
                            "prediction_masked_l1": frame_prediction_l1[frame_index],
                            "raw_ssr_masked_l1": frame_raw_l1[frame_index],
                            "prediction_masked_luminance": frame_prediction_luminance[frame_index],
                            "target_masked_luminance": frame_target_luminance[frame_index],
                            "prediction_masked_chroma": frame_prediction_chroma[frame_index],
                            "target_masked_chroma": frame_target_chroma[frame_index],
                            **{
                                name: values[frame_index]
                                for name, values in frame_hue.items()
                            },
                        }
                    )
                clips_stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                clips_stream.flush()

                if clip_index < arguments.preview_clips:
                    preview_directory = (
                        output_directory
                        / "previews"
                        / f"{_safe_directory_name(sequence_key)}_start_{record['start_frame']:04d}"
                    )
                    _save_previews(
                        preview_directory,
                        sample,
                        predictions,
                        recurrent_inputs,
                        frame_prediction_l1,
                        frame_stride=arguments.preview_frame_stride,
                    )
                print(
                    f"clip {clip_index + 1:4d}/{clip_count}: "
                    f"sequence={sequence_key}, start={record['start_frame']}, "
                    f"prediction_l1={prediction_l1:.6f}, raw_l1={raw_l1:.6f}"
                )

    overall_metrics = _add_improvement(_mean_metrics(clip_records))
    by_sequence = {
        name: {
            "clip_count": len(records),
            "metrics": _add_improvement(_mean_metrics(records)),
        }
        for name, records in sorted(sequence_records.items())
    }
    by_scene = _aggregate_clip_records(
        clip_records,
        lambda record: _hierarchy_key(str(record["sequence"]), 1),
    )
    by_path = _aggregate_clip_records(
        clip_records,
        lambda record: _hierarchy_key(str(record["sequence"]), 2),
    )
    target_luminance_groups = _aggregate_clip_records(
        clip_records,
        lambda record: record["target_luminance_bucket"],
    )
    by_target_luminance = {
        name: target_luminance_groups[name]
        for name in ("dark", "medium", "bright")
        if name in target_luminance_groups
    }
    frame_position_groups = _aggregate_frame_records(frame_records, "frame_position")
    by_frame_position = {
        name: frame_position_groups[name]
        for name in ("initial", "middle", "late")
        if name in frame_position_groups
    }
    frame_luminance_groups = _aggregate_frame_records(
        frame_records,
        "target_luminance_bucket",
    )
    by_frame_target_luminance = {
        name: frame_luminance_groups[name]
        for name in ("dark", "medium", "bright")
        if name in frame_luminance_groups
    }
    sequence_summaries = [
        {
            "sequence": name,
            "clip_count": value["clip_count"],
            "metrics": value["metrics"],
        }
        for name, value in by_sequence.items()
    ]
    worst_sequences = sorted(
        sequence_summaries,
        key=lambda value: value["metrics"]["prediction_masked_l1"],
        reverse=True,
    )[:10]
    most_regressed_sequences = sorted(
        [
            value
            for value in sequence_summaries
            if value["metrics"]["masked_l1_improvement"] < 0.0
        ],
        key=lambda value: value["metrics"]["masked_l1_improvement"],
    )[:10]
    summary = {
        "model": model_kind,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_best_validation_loss": float(
            checkpoint.get("best_validation_loss", float("nan"))
        ),
        "dataset_root": str(dataset_root),
        "output_directory": str(output_directory),
        "device": str(device),
        "amp_enabled": amp_enabled,
        "parameter_count": model.parameter_count,
        "sequence_count": len(sequences),
        "clip_count": len(clip_records),
        "training_sequence_overlap": overlaps,
        "configuration": {
            "clip_length": clip_length,
            "clip_stride": clip_stride,
            "crop_size": crop_size,
            "deployment_scale_probability": deployment_scale_probability,
            "deployment_scale_factor": deployment_scale_factor,
            "minimum_mask_fraction": minimum_mask_fraction,
            "seed": seed,
            "spatial_loss": spatial_loss_name,
            "spatial_weight": spatial_weight,
            "temporal_weight": temporal_weight,
            "temporal_epsilon": temporal_epsilon,
            "output_mode": output_mode,
            "architecture": architecture,
            "normalization": normalization,
            "masked_l1_weight": float(
                _checkpoint_argument(checkpoint, "masked_l1_weight", 0.0)
            ),
            "masked_chroma_weight": float(
                _checkpoint_argument(checkpoint, "masked_chroma_weight", 0.0)
            ),
            "masked_chroma_direction_weight": float(
                _checkpoint_argument(
                    checkpoint,
                    "masked_chroma_direction_weight",
                    0.0,
                )
            ),
            "target_chroma_gain": float(
                _checkpoint_argument(checkpoint, "target_chroma_gain", 0.0)
            ),
            "dark_luminance_threshold": arguments.dark_luminance_threshold,
            "bright_luminance_threshold": arguments.bright_luminance_threshold,
        },
        "overall": overall_metrics,
        "by_scene": by_scene,
        "by_path": by_path,
        "by_target_luminance": by_target_luminance,
        "by_frame_position": by_frame_position,
        "by_frame_target_luminance": by_frame_target_luminance,
        "by_sequence": by_sequence,
        "worst_sequences": worst_sequences,
        "most_regressed_sequences": most_regressed_sequences,
    }
    summary_path = output_directory / "summary.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    print(
        "Evaluation complete: "
        f"prediction_l1={overall_metrics['prediction_masked_l1']:.6f}, "
        f"raw_l1={overall_metrics['raw_ssr_masked_l1']:.6f}, "
        f"improvement={overall_metrics['masked_l1_improvement_ratio']:.2%}, "
        f"luminance_retention={overall_metrics['luminance_retention_ratio']:.2%}, "
        f"chroma_retention={overall_metrics['chroma_retention_ratio']:.2%}, "
        f"hue_cosine={overall_metrics['prediction_target_hue_cosine']:.3f}, "
        f"raw_hue_cosine={overall_metrics['raw_target_hue_cosine']:.3f}, "
        f"raw_supported_hue={overall_metrics['raw_supported_target_hue_cosine']:.3f}, "
        f"raw_color_coverage={overall_metrics['raw_color_evidence_fraction']:.1%}, "
        f"hue_concentration={overall_metrics['prediction_hue_concentration']:.3f}; "
        f"outputs={output_directory}"
    )
    target_bucket_counts = ", ".join(
        f"{name}: {value['clip_count']}"
        for name, value in by_target_luminance.items()
    )
    frame_bucket_counts = ", ".join(
        f"{name}: {value['frame_count']}"
        for name, value in by_frame_position.items()
    )
    print(
        f"Buckets: target={{{target_bucket_counts}}}, "
        f"frames={{{frame_bucket_counts}}}"
    )


if __name__ == "__main__":
    main()
