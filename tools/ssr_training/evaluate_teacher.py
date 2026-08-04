"""Evaluate a recurrent neural SSR teacher on held-out sequences."""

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
    from .model import create_teacher_unet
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
    from model import create_teacher_unet  # type: ignore[no-redef]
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
    return metrics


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
        description="Evaluate a trained dual-stream SSR teacher"
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--output-directory", type=Path, default=None)
    parser.add_argument("--clip-length", type=int, default=None)
    parser.add_argument("--clip-stride", type=int, default=None)
    parser.add_argument("--crop-size", type=int, default=None)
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
    for name in ("clip_length", "clip_stride", "crop_size"):
        value = getattr(arguments, name)
        if value is not None and value <= 0:
            raise ValueError(f"{name.replace('_', '-')} must be positive")
    if arguments.preview_clips < 0 or arguments.maximum_clips < 0:
        raise ValueError("preview-clips and maximum-clips must be non-negative")
    if arguments.preview_frame_stride <= 0:
        raise ValueError("preview-frame-stride must be positive")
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
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("model") != "teacher":
        raise ValueError(f"Checkpoint is not a teacher model: {checkpoint_path}")
    if tuple(checkpoint.get("input_channel_names", ())) != INPUT_CHANNEL_NAMES:
        raise ValueError("Checkpoint input channels do not match the current dataset")

    clip_length = arguments.clip_length or int(
        _checkpoint_argument(checkpoint, "clip_length", 10)
    )
    clip_stride = arguments.clip_stride or int(
        _checkpoint_argument(checkpoint, "clip_stride", 1)
    )
    crop_size = arguments.crop_size or int(
        _checkpoint_argument(checkpoint, "crop_size", 256)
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

    model = create_teacher_unet(int(checkpoint["base_channels"])).to(device)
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
        f"Teacher evaluation: device={device}, amp={amp_enabled}, "
        f"sequences={len(sequences)}, clips={clip_count}, crop={crop_size}"
    )
    if overlaps:
        print(
            "WARNING: evaluation includes sequences recorded in the checkpoint "
            "training split; reported metrics are not independent validation metrics."
        )

    clip_records: list[dict[str, Any]] = []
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
                frame_prediction_l1 = [
                    float(
                        masked_l1_loss(
                            prediction_sequence[index : index + 1],
                            target[index : index + 1].float(),
                            mask[index : index + 1].float(),
                        ).item()
                    )
                    for index in range(prediction_sequence.shape[0])
                ]
                prediction_l1 = sum(frame_prediction_l1) / len(frame_prediction_l1)
                raw_l1 = float(
                    masked_l1_loss(
                        sample["current"][:, 0:3].float(),
                        target.float(),
                        mask.float(),
                    ).item()
                )
                values = (total, spatial, temporal, ms_ssim, vgg)
                if not all(bool(torch.isfinite(value).all().item()) for value in values):
                    raise FloatingPointError(
                        f"Non-finite evaluation loss in clip {clip_index}"
                    )
                sequence_key = _sequence_key(sample["sequence_directory"], dataset_root)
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
                    "mask_fraction": float(mask.float().mean().item()),
                    "evaluation_ms_per_clip": elapsed_ms,
                    "evaluation_ms_per_frame": elapsed_ms / prediction_sequence.shape[0],
                    "frame_prediction_masked_l1": frame_prediction_l1,
                }
                _add_improvement(record)
                clip_records.append(record)
                sequence_records[sequence_key].append(record)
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
    summary = {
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
            "minimum_mask_fraction": minimum_mask_fraction,
            "seed": seed,
            "spatial_loss": spatial_loss_name,
            "spatial_weight": spatial_weight,
            "temporal_weight": temporal_weight,
            "temporal_epsilon": temporal_epsilon,
        },
        "overall": overall_metrics,
        "by_sequence": by_sequence,
    }
    summary_path = output_directory / "summary.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    print(
        "Evaluation complete: "
        f"prediction_l1={overall_metrics['prediction_masked_l1']:.6f}, "
        f"raw_l1={overall_metrics['raw_ssr_masked_l1']:.6f}, "
        f"improvement={overall_metrics['masked_l1_improvement_ratio']:.2%}; "
        f"outputs={output_directory}"
    )


if __name__ == "__main__":
    main()
