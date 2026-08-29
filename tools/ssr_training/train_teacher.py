"""Train the dual-stream neural SSR teacher on multiple recurrent sequences."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

try:
    from .augmentation import AugmentedSsrSequenceDataset
    from .dataset import (
        INPUT_CHANNEL_NAMES,
        SsrSequenceDataset,
        discover_sequence_directories,
        is_recurrent_sequence_directory,
    )
    from .losses import MaskedL1Loss, PaperSpatialLoss, TemporalSmapeLoss
    from .model import (
        SUPPORTED_ARCHITECTURES,
        SUPPORTED_NORMALIZATIONS,
        checkpoint_architecture,
        checkpoint_normalization,
        create_teacher_unet,
    )
    from .train_sequence_overfit import _unroll_sequence
except ImportError:
    from augmentation import AugmentedSsrSequenceDataset  # type: ignore[no-redef]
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
    )
    from model import (  # type: ignore[no-redef]
        SUPPORTED_ARCHITECTURES,
        SUPPORTED_NORMALIZATIONS,
        checkpoint_architecture,
        checkpoint_normalization,
        create_teacher_unet,
    )
    from train_sequence_overfit import _unroll_sequence  # type: ignore[no-redef]


DEFAULT_DATASET_ROOT = Path("target/bin/Debug/saved/ssr_dataset")
LOSS_NAMES = ("loss", "spatial_loss", "temporal_loss", "ms_ssim_loss", "vgg_loss")


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _sequence_frame_count(sequence_directory: Path) -> int:
    with (sequence_directory / "sequence.json").open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    return int(manifest.get("frame_count", len(manifest.get("frames", []))))


def _eligible_sequences(root: Path, clip_length: int) -> list[Path]:
    return [
        directory
        for directory in discover_sequence_directories(root)
        if is_recurrent_sequence_directory(directory)
        and _sequence_frame_count(directory) >= clip_length
    ]


def _split_sequences(
    dataset_root: Path,
    validation_root: Path | None,
    *,
    clip_length: int,
    validation_fraction: float,
    seed: int,
) -> tuple[list[Path], list[Path], str]:
    train_sequences = _eligible_sequences(dataset_root, clip_length)
    if not train_sequences:
        raise ValueError(
            f"No recurrent sequence below {dataset_root} has at least "
            f"{clip_length} frames"
        )
    if validation_root is not None:
        validation_sequences = _eligible_sequences(validation_root, clip_length)
        if not validation_sequences:
            raise ValueError(
                f"No eligible validation sequence was found below {validation_root}"
            )
        return train_sequences, validation_sequences, "separate_roots"
    if validation_fraction <= 0.0:
        return train_sequences, [], "disabled"
    if len(train_sequences) == 1:
        # Useful for pipeline checks. Real training should provide multiple
        # sequences or a separate validation root to avoid leakage.
        return train_sequences, list(train_sequences), "shared_single_sequence"

    shuffled = list(train_sequences)
    random.Random(seed).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * validation_fraction))
    validation_count = min(validation_count, len(shuffled) - 1)
    return (
        shuffled[validation_count:],
        shuffled[:validation_count],
        "sequence_directory_split",
    )


def _sequence_group_name(sequence_directory: Path, dataset_root: Path) -> str:
    """Return the top-level scene/group below a dataset root."""

    try:
        relative = sequence_directory.resolve().relative_to(dataset_root.resolve())
    except ValueError:
        return sequence_directory.parent.name or sequence_directory.name
    return relative.parts[0] if len(relative.parts) > 1 else sequence_directory.name


def _sequence_groups(
    sequences: list[Path],
    dataset_root: Path,
) -> dict[str, str]:
    return {
        str(sequence.resolve()): _sequence_group_name(sequence, dataset_root)
        for sequence in sequences
    }


def _sequence_path_name(sequence_directory: Path, dataset_root: Path) -> str:
    """Return the scene/path hierarchy below a dataset root."""

    try:
        relative = sequence_directory.resolve().relative_to(dataset_root.resolve())
    except ValueError:
        parent = sequence_directory.parent.name or "__root__"
        return f"{parent}/__root__"
    if len(relative.parts) >= 3:
        return "/".join(relative.parts[:2])
    scene = relative.parts[0] if relative.parts else sequence_directory.name
    return f"{scene}/__root__"


def _sequence_paths(
    sequences: list[Path],
    dataset_root: Path,
) -> dict[str, str]:
    return {
        str(sequence.resolve()): _sequence_path_name(sequence, dataset_root)
        for sequence in sequences
    }


def _scene_balanced_sample_weights(
    dataset: SsrSequenceDataset,
    group_by_sequence: dict[str, str],
) -> tuple[torch.Tensor, dict[str, int]]:
    clip_groups = [
        group_by_sequence[str(clip.sequence_directory.resolve())]
        for clip in dataset.clips
    ]
    group_counts = Counter(clip_groups)
    weights = torch.tensor(
        [1.0 / group_counts[group] for group in clip_groups],
        dtype=torch.double,
    )
    return weights, dict(sorted(group_counts.items()))


def _scene_path_balanced_sample_weights(
    dataset: SsrSequenceDataset,
    scene_by_sequence: dict[str, str],
    path_by_sequence: dict[str, str],
) -> tuple[torch.Tensor, dict[str, int], dict[str, int]]:
    """Equalize scenes, then paths within each scene, then clips per path."""

    clip_scenes: list[str] = []
    clip_paths: list[str] = []
    paths_by_scene: dict[str, set[str]] = {}
    for clip in dataset.clips:
        sequence = str(clip.sequence_directory.resolve())
        scene = scene_by_sequence[sequence]
        path = path_by_sequence[sequence]
        clip_scenes.append(scene)
        clip_paths.append(path)
        paths_by_scene.setdefault(scene, set()).add(path)

    scene_counts = Counter(clip_scenes)
    path_counts = Counter(clip_paths)
    weights = torch.tensor(
        [
            1.0 / (len(paths_by_scene[scene]) * path_counts[path])
            for scene, path in zip(clip_scenes, clip_paths)
        ],
        dtype=torch.double,
    )
    return (
        weights,
        dict(sorted(scene_counts.items())),
        dict(sorted(path_counts.items())),
    )


def _move_batch_to_device(
    batch: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }


def _create_loss_functions(
    arguments: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.nn.Module, TemporalSmapeLoss]:
    if arguments.spatial_loss == "paper":
        spatial: torch.nn.Module = PaperSpatialLoss(
            ms_ssim_weight=arguments.ms_ssim_weight,
            vgg_weight=arguments.vgg_weight,
            masked_l1_weight=arguments.masked_l1_weight,
            masked_chroma_weight=arguments.masked_chroma_weight,
            masked_chroma_direction_weight=(
                arguments.masked_chroma_direction_weight
            ),
            target_chroma_gain=arguments.target_chroma_gain,
            vgg_weights_path=arguments.vgg_weights,
            vgg_download_directory=arguments.vgg_download_directory,
        ).to(device)
    else:
        spatial = MaskedL1Loss()
    return spatial, TemporalSmapeLoss(arguments.temporal_epsilon)


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    spatial_loss: torch.nn.Module,
    temporal_loss: TemporalSmapeLoss,
    device: torch.device,
    *,
    spatial_weight: float,
    temporal_weight: float,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
    gradient_clip: float,
    maximum_steps: int,
    amp_enabled: bool,
    history_dropout_probability: float,
    sequence_groups: dict[str, str],
    sequence_paths: dict[str, str],
) -> tuple[dict[str, Any], int]:
    is_training = optimizer is not None
    model.train(is_training)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    totals = {name: 0.0 for name in LOSS_NAMES}
    gradient_norm_total = 0.0
    finite_gradient_count = 0
    gradient_overflow_steps = 0
    sampled_groups: Counter[str] = Counter()
    sampled_paths: Counter[str] = Counter()
    sampled_crop_categories: Counter[str] = Counter()
    sampled_deployment_scales: Counter[str] = Counter()
    batch_count = 0
    context = nullcontext() if is_training else torch.no_grad()
    with context:
        for batch in loader:
            if maximum_steps > 0 and batch_count >= maximum_steps:
                break
            sample = _move_batch_to_device(batch, device)
            for sequence_directory in batch.get("sequence_directory", []):
                resolved = str(Path(sequence_directory).resolve())
                sampled_groups[sequence_groups.get(resolved, "unknown")] += 1
                sampled_paths[sequence_paths.get(resolved, "unknown")] += 1
            for category in batch.get("crop_sampling_category", []):
                sampled_crop_categories[str(category)] += 1
            scaled_values = batch.get("deployment_scaled", [])
            for scaled in scaled_values:
                is_scaled = bool(scaled.item()) if hasattr(scaled, "item") else bool(scaled)
                sampled_deployment_scales["scaled" if is_scaled else "native"] += 1
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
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
                    history_dropout_probability=(
                        history_dropout_probability if is_training else 0.0
                    ),
                )
                loss_values = result[:5]

            non_finite_losses = [
                name
                for name, value in zip(LOSS_NAMES, loss_values)
                if not bool(torch.isfinite(value.detach()).all().item())
            ]
            if non_finite_losses:
                phase = "training" if is_training else "validation"
                loss_summary = ", ".join(
                    f"{name}={float(value.detach().float().item())}"
                    for name, value in zip(LOSS_NAMES, loss_values)
                )
                sequence_directories = sample.get(
                    "sequence_directory",
                    "unknown sequence",
                )
                raise FloatingPointError(
                    f"Non-finite {phase} loss in batch {batch_count + 1} "
                    f"for {sequence_directories}: "
                    f"{', '.join(non_finite_losses)}; {loss_summary}"
                )

            if optimizer is not None:
                scaler.scale(loss_values[0]).backward()
                scaler.unscale_(optimizer)
                if gradient_clip > 0.0:
                    gradient_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        gradient_clip,
                    )
                else:
                    gradients = [
                        parameter.grad.detach().norm()
                        for parameter in model.parameters()
                        if parameter.grad is not None
                    ]
                    gradient_norm = (
                        torch.linalg.vector_norm(torch.stack(gradients))
                        if gradients
                        else torch.tensor(0.0, device=device)
                    )
                scaler.step(optimizer)
                scaler.update()
                if bool(torch.isfinite(gradient_norm.detach()).all().item()):
                    gradient_norm_total += float(gradient_norm)
                    finite_gradient_count += 1
                else:
                    # GradScaler detects these non-finite gradients during
                    # unscale_(), skips the optimizer step, and lowers its
                    # scale. Record the calibration event without poisoning
                    # the epoch's otherwise finite gradient statistic.
                    gradient_overflow_steps += 1

            for name, value in zip(LOSS_NAMES, loss_values):
                totals[name] += float(value.detach().item())
            batch_count += 1

    if batch_count == 0:
        raise RuntimeError("The data loader produced no training clips")
    metrics = {
        name: value / batch_count
        for name, value in totals.items()
    }
    metrics["sampled_groups"] = dict(sorted(sampled_groups.items()))
    metrics["sampled_paths"] = dict(sorted(sampled_paths.items()))
    metrics["sampled_crop_categories"] = dict(
        sorted(sampled_crop_categories.items())
    )
    metrics["sampled_deployment_scales"] = dict(
        sorted(sampled_deployment_scales.items())
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        bytes_per_mib = 1024.0 * 1024.0
        metrics["peak_cuda_allocated_mib"] = (
            torch.cuda.max_memory_allocated(device) / bytes_per_mib
        )
        metrics["peak_cuda_reserved_mib"] = (
            torch.cuda.max_memory_reserved(device) / bytes_per_mib
        )
    if is_training:
        metrics["gradient_norm"] = (
            gradient_norm_total / finite_gradient_count
            if finite_gradient_count > 0
            else 0.0
        )
        metrics["gradient_overflow_steps"] = gradient_overflow_steps
    return metrics, batch_count


def _serializable_arguments(arguments: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(arguments).items()
    }


def _save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    best_validation_loss: float,
    base_channels: int,
    arguments: argparse.Namespace,
    train_sequences: list[Path],
    validation_sequences: list[Path],
    loader_generator: torch.Generator,
    train_dataset: SsrSequenceDataset,
) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_validation_loss": best_validation_loss,
            "model": "teacher",
            "architecture": model.architecture,
            "normalization": model.normalization_name,
            "activation": model.activation_name,
            "base_channels": base_channels,
            "feature_channels": list(model.feature_channels),
            "hidden_feature_channels": model.hidden_feature_channels,
            "input_channel_names": INPUT_CHANNEL_NAMES,
            "arguments": _serializable_arguments(arguments),
            "train_sequences": [str(path) for path in train_sequences],
            "validation_sequences": [str(path) for path in validation_sequences],
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            "cuda_random_state": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            ),
            "loader_generator_state": loader_generator.get_state(),
            "train_crop_rng_state": train_dataset.get_main_rng_state(),
        },
        temporary_path,
    )
    temporary_path.replace(path)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the dual-stream neural SSR teacher"
    )
    parser.add_argument(
        "dataset_root",
        nargs="?",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
    )
    parser.add_argument("--validation-root", type=Path, default=None)
    parser.add_argument("--output-directory", type=Path, default=Path("target/ssr_teacher_training"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--clip-length", type=int, default=10)
    parser.add_argument("--clip-stride", type=int, default=1)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument(
        "--deployment-scale-probability",
        type=float,
        default=0.0,
        help=(
            "Probability of loading crop-size * deployment-scale-factor and "
            "downsampling it with the runtime feature contract."
        ),
    )
    parser.add_argument(
        "--deployment-scale-factor",
        type=int,
        default=4,
        help="Linear source-crop scale for deployment-distribution samples",
    )
    parser.add_argument("--minimum-mask-fraction", type=float, default=0.01)
    parser.add_argument(
        "--sequence-sampling",
        choices=("shuffle", "scene-balanced", "scene-path-balanced"),
        default="scene-path-balanced",
    )
    parser.add_argument(
        "--crop-sampling",
        choices=("mask", "energy-stratified"),
        default="energy-stratified",
    )
    parser.add_argument("--mask-crop-probability", type=float, default=0.6)
    parser.add_argument("--high-energy-crop-probability", type=float, default=0.3)
    parser.add_argument("--high-chroma-crop-probability", type=float, default=0.0)
    parser.add_argument("--dark-crop-probability", type=float, default=0.1)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--steps-per-epoch", type=int, default=0)
    parser.add_argument("--validation-steps", type=int, default=0)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument(
        "--architecture",
        choices=SUPPORTED_ARCHITECTURES,
        default="paper",
    )
    parser.add_argument(
        "--normalization",
        choices=SUPPORTED_NORMALIZATIONS,
        default=None,
        help="Default: groupnorm for legacy, none for paper",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--spatial-loss", choices=("paper", "l1"), default="paper")
    parser.add_argument("--ms-ssim-weight", type=float, default=0.9)
    parser.add_argument("--vgg-weight", type=float, default=0.1)
    parser.add_argument(
        "--masked-l1-weight",
        type=float,
        default=0.0,
        help="Blend masked L1 into Paper loss; 0.1 means 90%% Paper + 10%% L1",
    )
    parser.add_argument(
        "--masked-chroma-weight",
        type=float,
        default=0.0,
        help=(
            "Blend masked YCoCg opponent-chroma L1 into Paper loss without "
            "directly increasing luminance; 0 preserves the paper baseline"
        ),
    )
    parser.add_argument(
        "--target-chroma-gain",
        type=float,
        default=0.0,
        help=(
            "Increase opponent-chroma loss weight on saturated GT pixels; "
            "the weighted loss is normalized, and 0 preserves uniform weighting"
        ),
    )
    parser.add_argument(
        "--masked-chroma-direction-weight",
        type=float,
        default=0.0,
        help=(
            "Blend target-chroma-weighted angular hue loss into Paper loss; "
            "0 preserves the previous objective"
        ),
    )
    parser.add_argument("--vgg-weights", type=Path, default=None)
    parser.add_argument(
        "--vgg-download-directory",
        type=Path,
        default=None,
        help="VGG19 cache directory (default: persistent PyTorch hub cache)",
    )
    parser.add_argument("--spatial-weight", type=float, default=0.9)
    parser.add_argument("--temporal-weight", type=float, default=0.1)
    parser.add_argument("--temporal-epsilon", type=float, default=1e-3)
    parser.add_argument(
        "--history-dropout-probability",
        type=float,
        default=0.0,
        help=(
            "Per-clip-frame probability of clearing both recurrent histories "
            "during training; validation always uses intact recurrence"
        ),
    )
    parser.add_argument("--horizontal-flip-probability", type=float, default=0.5)
    parser.add_argument("--vertical-flip-probability", type=float, default=0.5)
    parser.add_argument("--no-rotation", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output-mode",
        choices=("direct", "residual"),
        default="direct",
    )
    return parser.parse_args()


def _validate_arguments(arguments: argparse.Namespace) -> None:
    positive_names = (
        "epochs",
        "clip_length",
        "clip_stride",
        "crop_size",
        "deployment_scale_factor",
        "batch_size",
        "base_channels",
        "checkpoint_every",
    )
    for name in positive_names:
        if getattr(arguments, name) <= 0:
            raise ValueError(f"{name.replace('_', '-')} must be positive")
    if arguments.num_workers < 0:
        raise ValueError("num-workers must be non-negative")
    if arguments.steps_per_epoch < 0 or arguments.validation_steps < 0:
        raise ValueError("step limits must be non-negative")
    if not 0.0 <= arguments.validation_fraction < 1.0:
        raise ValueError("validation-fraction must be in [0,1)")
    if not 0.0 <= arguments.minimum_mask_fraction <= 1.0:
        raise ValueError("minimum-mask-fraction must be in [0,1]")
    if not 0.0 <= arguments.deployment_scale_probability <= 1.0:
        raise ValueError("deployment-scale-probability must be in [0,1]")
    crop_probabilities = (
        arguments.mask_crop_probability,
        arguments.high_energy_crop_probability,
        arguments.high_chroma_crop_probability,
        arguments.dark_crop_probability,
    )
    if any(value < 0.0 for value in crop_probabilities):
        raise ValueError("crop probabilities must be non-negative")
    if (
        arguments.crop_sampling == "energy-stratified"
        and sum(crop_probabilities) <= 0.0
    ):
        raise ValueError("energy-stratified crop probabilities must sum above zero")
    if not 0.0 <= arguments.horizontal_flip_probability <= 1.0:
        raise ValueError("horizontal-flip-probability must be in [0,1]")
    if not 0.0 <= arguments.vertical_flip_probability <= 1.0:
        raise ValueError("vertical-flip-probability must be in [0,1]")
    if arguments.learning_rate <= 0.0:
        raise ValueError("learning-rate must be positive")
    if arguments.weight_decay < 0.0:
        raise ValueError("weight-decay must be non-negative")
    if arguments.spatial_weight < 0.0 or arguments.temporal_weight < 0.0:
        raise ValueError("spatiotemporal weights must be non-negative")
    if arguments.spatial_weight == 0.0 and arguments.temporal_weight == 0.0:
        raise ValueError("at least one spatiotemporal component must be enabled")
    if arguments.ms_ssim_weight < 0.0 or arguments.vgg_weight < 0.0:
        raise ValueError("spatial component weights must be non-negative")
    if min(
        arguments.masked_l1_weight,
        arguments.masked_chroma_weight,
        arguments.masked_chroma_direction_weight,
    ) < 0.0:
        raise ValueError("masked auxiliary weights must be non-negative")
    if arguments.target_chroma_gain < 0.0:
        raise ValueError("target-chroma-gain must be non-negative")
    if (
        arguments.masked_l1_weight
        + arguments.masked_chroma_weight
        + arguments.masked_chroma_direction_weight
        > 1.0
    ):
        raise ValueError("masked auxiliary weights must sum to at most one")
    if (
        arguments.spatial_loss != "paper"
        and (
            arguments.masked_l1_weight > 0.0
            or arguments.masked_chroma_weight > 0.0
            or arguments.masked_chroma_direction_weight > 0.0
        )
    ):
        raise ValueError("masked auxiliary weights require --spatial-loss paper")
    if arguments.spatial_loss == "paper" and arguments.ms_ssim_weight == 0.0 and arguments.vgg_weight == 0.0:
        raise ValueError("at least one paper spatial component must be enabled")
    if arguments.temporal_epsilon <= 0.0:
        raise ValueError("temporal-epsilon must be positive")
    if not 0.0 <= arguments.history_dropout_probability <= 1.0:
        raise ValueError("history-dropout-probability must be in [0,1]")
    if arguments.vgg_weights is not None and not arguments.vgg_weights.is_file():
        raise FileNotFoundError(arguments.vgg_weights)
    if arguments.resume is not None and not arguments.resume.is_file():
        raise FileNotFoundError(arguments.resume)
    if arguments.architecture == "legacy" and arguments.normalization != "groupnorm":
        raise ValueError("legacy architecture requires --normalization groupnorm")
    if arguments.architecture == "paper" and arguments.output_mode != "direct":
        raise ValueError("paper architecture currently requires --output-mode direct")


def main() -> None:
    arguments = parse_arguments()
    if arguments.normalization is None:
        arguments.normalization = (
            "groupnorm" if arguments.architecture == "legacy" else "none"
        )
    _validate_arguments(arguments)
    random.seed(arguments.seed)
    np.random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(arguments.seed)

    device = _select_device(arguments.device)
    amp_enabled = bool(arguments.amp and device.type == "cuda")
    train_sequences, validation_sequences, split_mode = _split_sequences(
        arguments.dataset_root.resolve(),
        arguments.validation_root.resolve() if arguments.validation_root else None,
        clip_length=arguments.clip_length,
        validation_fraction=arguments.validation_fraction,
        seed=arguments.seed,
    )
    dataset_root = arguments.dataset_root.resolve()
    validation_root = (
        arguments.validation_root.resolve()
        if arguments.validation_root
        else dataset_root
    )
    train_sequence_groups = _sequence_groups(train_sequences, dataset_root)
    train_sequence_paths = _sequence_paths(train_sequences, dataset_root)
    validation_sequence_groups = _sequence_groups(
        validation_sequences,
        validation_root,
    )
    validation_sequence_paths = _sequence_paths(
        validation_sequences,
        validation_root,
    )
    train_base = SsrSequenceDataset(
        train_sequences,
        clip_length=arguments.clip_length,
        clip_stride=arguments.clip_stride,
        crop_size=arguments.crop_size,
        minimum_mask_fraction=arguments.minimum_mask_fraction,
        crop_sampling=arguments.crop_sampling,
        mask_crop_probability=arguments.mask_crop_probability,
        high_energy_crop_probability=arguments.high_energy_crop_probability,
        high_chroma_crop_probability=arguments.high_chroma_crop_probability,
        dark_crop_probability=arguments.dark_crop_probability,
        deployment_scale_probability=arguments.deployment_scale_probability,
        deployment_scale_factor=arguments.deployment_scale_factor,
        seed=arguments.seed,
        random_crop_each_access=True,
    )
    train_dataset = AugmentedSsrSequenceDataset(
        train_base,
        rotation_enabled=not arguments.no_rotation,
        horizontal_flip_probability=arguments.horizontal_flip_probability,
        vertical_flip_probability=arguments.vertical_flip_probability,
    )
    validation_dataset = (
        SsrSequenceDataset(
            validation_sequences,
            clip_length=arguments.clip_length,
            clip_stride=arguments.clip_stride,
            crop_size=arguments.crop_size,
            minimum_mask_fraction=arguments.minimum_mask_fraction,
            deployment_scale_probability=arguments.deployment_scale_probability,
            deployment_scale_factor=arguments.deployment_scale_factor,
            seed=arguments.seed + 1,
            random_crop_each_access=False,
        )
        if validation_sequences
        else None
    )
    loader_generator = torch.Generator().manual_seed(arguments.seed)
    loader_options = {
        "batch_size": arguments.batch_size,
        "num_workers": arguments.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": arguments.num_workers > 0,
    }
    train_sampler = None
    scene_weights, train_group_clip_counts = _scene_balanced_sample_weights(
        train_base,
        train_sequence_groups,
    )
    path_weights, _, train_path_clip_counts = _scene_path_balanced_sample_weights(
        train_base,
        train_sequence_groups,
        train_sequence_paths,
    )
    if arguments.sequence_sampling == "scene-balanced":
        train_sampler = WeightedRandomSampler(
            scene_weights,
            num_samples=len(train_base),
            replacement=True,
            generator=loader_generator,
        )
    elif arguments.sequence_sampling == "scene-path-balanced":
        train_sampler = WeightedRandomSampler(
            path_weights,
            num_samples=len(train_base),
            replacement=True,
            generator=loader_generator,
        )
    train_loader = DataLoader(
        train_dataset,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        generator=loader_generator,
        **loader_options,
    )
    validation_loader = (
        DataLoader(validation_dataset, shuffle=False, **loader_options)
        if validation_dataset is not None
        else None
    )

    model = create_teacher_unet(
        arguments.base_channels,
        architecture=arguments.architecture,
        normalization=arguments.normalization,
        output_mode=arguments.output_mode,
    ).to(device)
    spatial_loss, temporal_loss = _create_loss_functions(arguments, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=arguments.learning_rate,
        weight_decay=arguments.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    start_epoch = 1
    global_step = 0
    best_validation_loss = float("inf")
    if arguments.resume is not None:
        checkpoint = torch.load(arguments.resume, map_location=device, weights_only=False)
        if checkpoint.get("model") != "teacher":
            raise ValueError("Resume checkpoint is not a teacher model")
        if checkpoint_architecture(checkpoint) != arguments.architecture:
            raise ValueError(
                "Resume architecture does not match --architecture: "
                f"{checkpoint_architecture(checkpoint)} vs {arguments.architecture}"
            )
        if checkpoint_normalization(checkpoint) != arguments.normalization:
            raise ValueError(
                "Resume normalization does not match --normalization: "
                f"{checkpoint_normalization(checkpoint)} vs {arguments.normalization}"
            )
        if int(checkpoint["base_channels"]) != arguments.base_channels:
            raise ValueError(
                "Resume base width does not match --base-channels: "
                f"{checkpoint['base_channels']} vs {arguments.base_channels}"
            )
        checkpoint_output_mode = str(
            checkpoint.get("arguments", {}).get("output_mode", "direct")
        )
        if checkpoint_output_mode != arguments.output_mode:
            raise ValueError(
                "Resume output mode does not match --output-mode: "
                f"{checkpoint_output_mode} vs {arguments.output_mode}"
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        # Command-line fine-tuning settings should not be silently replaced by
        # the optimizer hyperparameters serialized in the old checkpoint.
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = arguments.learning_rate
            parameter_group["weight_decay"] = arguments.weight_decay
        scaler.load_state_dict(checkpoint.get("scaler_state_dict", {}))
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint.get("global_step", 0))
        best_validation_loss = float(checkpoint.get("best_validation_loss", float("inf")))
        previous_arguments = checkpoint.get("arguments", {})
        validation_contract_defaults = {
            "crop_size": 256,
            "deployment_scale_probability": 0.0,
            "deployment_scale_factor": 4,
            "spatial_loss": "paper",
            "ms_ssim_weight": 0.9,
            "vgg_weight": 0.1,
            "masked_l1_weight": 0.0,
            "masked_chroma_weight": 0.0,
            "masked_chroma_direction_weight": 0.0,
            "target_chroma_gain": 0.0,
            "spatial_weight": 0.9,
            "temporal_weight": 0.1,
            "temporal_epsilon": 1e-3,
        }
        changed_validation_contract = []
        for name, default in validation_contract_defaults.items():
            previous_value = previous_arguments.get(name, default)
            current_value = getattr(arguments, name)
            if previous_value != current_value:
                changed_validation_contract.append(
                    f"{name}: {previous_value!r} -> {current_value!r}"
                )
        if changed_validation_contract:
            # The old best score is not comparable under a different loss or
            # validation sampling distribution.  Reset it so fine-tuning can
            # always emit a meaningful best checkpoint.
            best_validation_loss = float("inf")
            print(
                "Resume validation contract changed; resetting best score: "
                + ", ".join(changed_validation_contract)
            )
        random.setstate(checkpoint["python_random_state"])
        np.random.set_state(checkpoint["numpy_random_state"])
        torch.set_rng_state(checkpoint["torch_random_state"].cpu())
        if torch.cuda.is_available() and checkpoint.get("cuda_random_state") is not None:
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in checkpoint["cuda_random_state"]]
            )
        if "loader_generator_state" in checkpoint:
            loader_generator.set_state(checkpoint["loader_generator_state"].cpu())
        if "train_crop_rng_state" in checkpoint:
            train_base.set_main_rng_state(checkpoint["train_crop_rng_state"])

    output_directory = arguments.output_directory.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    configuration = {
        "arguments": _serializable_arguments(arguments),
        "device": str(device),
        "amp_enabled": amp_enabled,
        "parameter_count": model.parameter_count,
        "feature_channels": list(model.feature_channels),
        "split_mode": split_mode,
        "train_sequences": [str(path) for path in train_sequences],
        "validation_sequences": [str(path) for path in validation_sequences],
        "train_clip_count": len(train_base),
        "train_group_clip_counts": train_group_clip_counts,
        "train_path_clip_counts": train_path_clip_counts,
        "validation_clip_count": len(validation_dataset) if validation_dataset else 0,
    }
    with (output_directory / "training_config.json").open("w", encoding="utf-8") as stream:
        json.dump(configuration, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    print(
        f"Teacher device={device}, amp={amp_enabled}, parameters={model.parameter_count:,}, "
        f"train_clips={len(train_base)}, validation_clips={configuration['validation_clip_count']}"
    )
    print(f"Sequence split: {split_mode}")
    print(
        f"Sampling: sequences={arguments.sequence_sampling}, "
        f"crops={arguments.crop_sampling}, groups={train_group_clip_counts}"
    )
    print(f"Sampling paths: {train_path_clip_counts}")
    if split_mode == "shared_single_sequence":
        print("WARNING: training and validation share one sequence; use this only for pipeline checks.")

    metrics_path = output_directory / "metrics.jsonl"
    start_time = time.perf_counter()
    for epoch in range(start_epoch, arguments.epochs + 1):
        train_metrics, train_steps = _run_epoch(
            model,
            train_loader,
            spatial_loss,
            temporal_loss,
            device,
            spatial_weight=arguments.spatial_weight,
            temporal_weight=arguments.temporal_weight,
            optimizer=optimizer,
            scaler=scaler,
            gradient_clip=arguments.gradient_clip,
            maximum_steps=arguments.steps_per_epoch,
            amp_enabled=amp_enabled,
            history_dropout_probability=arguments.history_dropout_probability,
            sequence_groups=train_sequence_groups,
            sequence_paths=train_sequence_paths,
        )
        global_step += train_steps
        validation_metrics = None
        if validation_loader is not None:
            validation_metrics, _ = _run_epoch(
                model,
                validation_loader,
                spatial_loss,
                temporal_loss,
                device,
                spatial_weight=arguments.spatial_weight,
                temporal_weight=arguments.temporal_weight,
                optimizer=None,
                scaler=scaler,
                gradient_clip=arguments.gradient_clip,
                maximum_steps=arguments.validation_steps,
                amp_enabled=amp_enabled,
                history_dropout_probability=0.0,
                sequence_groups=validation_sequence_groups,
                sequence_paths=validation_sequence_paths,
            )

        elapsed = time.perf_counter() - start_time
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "elapsed_seconds": elapsed,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        validation_text = (
            f", val={validation_metrics['loss']:.6f}"
            if validation_metrics is not None
            else ""
        )
        print(
            f"epoch {epoch:4d}/{arguments.epochs}: train={train_metrics['loss']:.6f}"
            f"{validation_text}, grad={train_metrics['gradient_norm']:.4f}, elapsed={elapsed:.1f}s"
            + (
                f", peak_vram={train_metrics['peak_cuda_reserved_mib']:.0f} MiB"
                if "peak_cuda_reserved_mib" in train_metrics
                else ""
            )
            + (
                f", gradient_overflows={train_metrics['gradient_overflow_steps']}"
                if train_metrics["gradient_overflow_steps"] > 0
                else ""
            )
        )
        print(
            f"  sampled groups={train_metrics['sampled_groups']}, "
            f"crops={train_metrics['sampled_crop_categories']}, "
            f"deployment={train_metrics['sampled_deployment_scales']}"
        )
        print(f"  sampled paths={train_metrics['sampled_paths']}")

        validation_value = (
            validation_metrics["loss"]
            if validation_metrics is not None
            else train_metrics["loss"]
        )
        is_best = validation_value < best_validation_loss
        if is_best:
            best_validation_loss = validation_value
        if epoch % arguments.checkpoint_every == 0 or epoch == arguments.epochs:
            _save_checkpoint(
                output_directory / "teacher_latest.pt",
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                global_step=global_step,
                best_validation_loss=best_validation_loss,
                base_channels=arguments.base_channels,
                arguments=arguments,
                train_sequences=train_sequences,
                validation_sequences=validation_sequences,
                loader_generator=loader_generator,
                train_dataset=train_base,
            )
        if is_best:
            _save_checkpoint(
                output_directory / "teacher_best.pt",
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                global_step=global_step,
                best_validation_loss=best_validation_loss,
                base_channels=arguments.base_channels,
                arguments=arguments,
                train_sequences=train_sequences,
                validation_sequences=validation_sequences,
                loader_generator=loader_generator,
                train_dataset=train_base,
            )

    print(
        f"Training complete. best_validation_loss={best_validation_loss:.6f}; "
        f"outputs={output_directory}"
    )


if __name__ == "__main__":
    main()
