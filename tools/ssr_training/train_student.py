"""Train the compact recurrent SSR student with teacher knowledge distillation."""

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
    from .dataset import INPUT_CHANNEL_NAMES, SsrSequenceDataset, build_recurrent_input
    from .losses import (
        MaskedL1Loss,
        PaperSpatialLoss,
        TemporalSmapeLoss,
        masked_feature_l2_loss,
    )
    from .model import (
        SUPPORTED_ARCHITECTURES,
        SUPPORTED_NORMALIZATIONS,
        StudentFeatureAlignment,
        checkpoint_architecture,
        checkpoint_normalization,
        create_student_unet,
        create_teacher_unet,
    )
    from .train_teacher import (
        DEFAULT_DATASET_ROOT,
        _move_batch_to_device,
        _scene_balanced_sample_weights,
        _scene_path_balanced_sample_weights,
        _select_device,
        _sequence_groups,
        _sequence_paths,
        _serializable_arguments,
        _split_sequences,
    )
except ImportError:
    from augmentation import AugmentedSsrSequenceDataset  # type: ignore[no-redef]
    from dataset import (  # type: ignore[no-redef]
        INPUT_CHANNEL_NAMES,
        SsrSequenceDataset,
        build_recurrent_input,
    )
    from losses import (  # type: ignore[no-redef]
        MaskedL1Loss,
        PaperSpatialLoss,
        TemporalSmapeLoss,
        masked_feature_l2_loss,
    )
    from model import (  # type: ignore[no-redef]
        SUPPORTED_ARCHITECTURES,
        SUPPORTED_NORMALIZATIONS,
        StudentFeatureAlignment,
        checkpoint_architecture,
        checkpoint_normalization,
        create_student_unet,
        create_teacher_unet,
    )
    from train_teacher import (  # type: ignore[no-redef]
        DEFAULT_DATASET_ROOT,
        _move_batch_to_device,
        _scene_balanced_sample_weights,
        _scene_path_balanced_sample_weights,
        _select_device,
        _sequence_groups,
        _sequence_paths,
        _serializable_arguments,
        _split_sequences,
    )


METRIC_NAMES = (
    "objective_loss",
    "gt_loss",
    "spatial_loss",
    "temporal_loss",
    "ms_ssim_loss",
    "vgg_loss",
    "kd_loss",
    "kd_output_loss",
    "kd_feature_loss",
)


def _spatial_components(
    loss_function: torch.nn.Module,
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if isinstance(loss_function, PaperSpatialLoss):
        return loss_function.components(prediction, target, mask)
    loss = loss_function(prediction, target, mask)
    zero = prediction.sum() * 0.0
    return loss, zero, zero


def _sequence_tensors(sample: dict[str, Any]) -> tuple[torch.Tensor, ...]:
    current = sample["current"]
    target = sample["target"]
    mask = sample["mask"]
    if current.ndim == 4:
        return (
            current.unsqueeze(0),
            target.unsqueeze(0),
            mask.unsqueeze(0),
            sample["glossy_grid"].unsqueeze(0),
            sample["geometry_grid"].unsqueeze(0),
            sample["glossy_valid"].unsqueeze(0),
            sample["geometry_valid"].unsqueeze(0),
        )
    if current.ndim == 5:
        return (
            current,
            target,
            mask,
            sample["glossy_grid"],
            sample["geometry_grid"],
            sample["glossy_valid"],
            sample["geometry_valid"],
        )
    raise ValueError(
        "Sequence current tensor must use [T,C,H,W] or [B,T,C,H,W], got "
        f"{tuple(current.shape)}"
    )


def _unroll_student_sequence(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    alignment: torch.nn.Module,
    spatial_loss_function: torch.nn.Module,
    temporal_loss_function: TemporalSmapeLoss,
    sample: dict[str, Any],
    *,
    spatial_weight: float,
    temporal_weight: float,
    gt_weight: float,
    kd_weight: float,
    feature_weight: float,
    history_dropout_probability: float = 0.0,
) -> dict[str, Any]:
    """Unroll Student history and distill Teacher on the exact same inputs."""

    (
        current,
        target,
        mask,
        glossy_grid,
        geometry_grid,
        glossy_valid,
        geometry_valid,
    ) = _sequence_tensors(sample)
    batch_size, frame_count, _, height, width = current.shape
    if not 0.0 <= history_dropout_probability <= 1.0:
        raise ValueError("history_dropout_probability must be in [0,1]")
    previous_prediction = torch.zeros(
        (batch_size, 3, height, width),
        dtype=current.dtype,
        device=current.device,
    )
    predictions: list[torch.Tensor] = []
    recurrent_inputs: list[torch.Tensor] = []
    gt_spatial_losses: list[torch.Tensor] = []
    ms_ssim_losses: list[torch.Tensor] = []
    vgg_losses: list[torch.Tensor] = []
    kd_output_losses: list[torch.Tensor] = []
    kd_feature_losses: list[torch.Tensor] = []

    for frame_index in range(frame_count):
        recurrent_input = build_recurrent_input(
            current[:, frame_index],
            previous_prediction,
            glossy_grid[:, frame_index],
            geometry_grid[:, frame_index],
            glossy_valid[:, frame_index],
            geometry_valid[:, frame_index],
        )
        if history_dropout_probability > 0.0 and frame_index > 0:
            keep_history = (
                torch.rand(
                    (batch_size, 1, 1, 1),
                    device=recurrent_input.device,
                ) >= history_dropout_probability
            ).to(dtype=recurrent_input.dtype)
            recurrent_input = torch.cat(
                (
                    recurrent_input[:, :9],
                    recurrent_input[:, 9:] * keep_history,
                ),
                dim=1,
            )
        student_output, student_feature = student.forward_with_features(recurrent_input)
        frame_mask = mask[:, frame_index]
        gt_spatial, frame_ms_ssim, frame_vgg = _spatial_components(
            spatial_loss_function,
            student_output,
            target[:, frame_index],
            frame_mask,
        )
        if kd_weight > 0.0:
            # The frozen Teacher observes the same recurrent state as the
            # Student, aligning targets on the Student's inference history.
            with torch.no_grad():
                teacher_output, teacher_feature = teacher.forward_with_features(
                    recurrent_input.detach()
                )
            kd_output, _, _ = _spatial_components(
                spatial_loss_function,
                student_output,
                teacher_output,
                frame_mask,
            )
            kd_feature = (
                masked_feature_l2_loss(
                    alignment(student_feature),
                    teacher_feature,
                    frame_mask,
                )
                if feature_weight > 0.0
                else student_output.sum() * 0.0
            )
        else:
            # Direct-training ablation: avoid paying for an unused Teacher.
            kd_output = student_output.sum() * 0.0
            kd_feature = student_output.sum() * 0.0
        recurrent_inputs.append(recurrent_input)
        predictions.append(student_output)
        gt_spatial_losses.append(gt_spatial)
        ms_ssim_losses.append(frame_ms_ssim)
        vgg_losses.append(frame_vgg)
        kd_output_losses.append(kd_output)
        kd_feature_losses.append(kd_feature)
        # Preserve full recurrent gradients through all ten frames.
        previous_prediction = student_output

    spatial_loss = torch.stack(gt_spatial_losses).mean()
    ms_ssim_loss = torch.stack(ms_ssim_losses).mean()
    vgg_loss = torch.stack(vgg_losses).mean()
    prediction_sequence = torch.stack(predictions, dim=1)
    temporal_loss = temporal_loss_function(prediction_sequence, target, mask)
    gt_loss = spatial_weight * spatial_loss + temporal_weight * temporal_loss
    kd_output_loss = torch.stack(kd_output_losses).mean()
    kd_feature_loss = torch.stack(kd_feature_losses).mean()
    kd_loss = kd_output_loss + feature_weight * kd_feature_loss
    objective_loss = gt_weight * gt_loss + kd_weight * kd_loss
    return {
        "objective_loss": objective_loss,
        "gt_loss": gt_loss,
        "spatial_loss": spatial_loss,
        "temporal_loss": temporal_loss,
        "ms_ssim_loss": ms_ssim_loss,
        "vgg_loss": vgg_loss,
        "kd_loss": kd_loss,
        "kd_output_loss": kd_output_loss,
        "kd_feature_loss": kd_feature_loss,
        "predictions": predictions,
        "recurrent_inputs": recurrent_inputs,
    }


def _run_epoch(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    alignment: torch.nn.Module,
    loader: DataLoader,
    spatial_loss: torch.nn.Module,
    temporal_loss: TemporalSmapeLoss,
    device: torch.device,
    arguments: argparse.Namespace,
    *,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
    maximum_steps: int,
    sequence_groups: dict[str, str],
    sequence_paths: dict[str, str],
    amp_enabled: bool,
) -> tuple[dict[str, Any], int]:
    is_training = optimizer is not None
    student.train(is_training)
    alignment.train(is_training)
    teacher.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    totals = {name: 0.0 for name in METRIC_NAMES}
    gradient_norm_total = 0.0
    finite_gradient_count = 0
    gradient_overflows = 0
    sampled_groups: Counter[str] = Counter()
    sampled_paths: Counter[str] = Counter()
    sampled_crops: Counter[str] = Counter()
    sampled_deployment_scales: Counter[str] = Counter()
    batch_count = 0
    context = nullcontext() if is_training else torch.no_grad()
    trainable_parameters = list(student.parameters()) + list(alignment.parameters())
    with context:
        for batch in loader:
            if maximum_steps > 0 and batch_count >= maximum_steps:
                break
            sample = _move_batch_to_device(batch, device)
            for directory in batch.get("sequence_directory", []):
                resolved = str(Path(directory).resolve())
                sampled_groups[sequence_groups.get(resolved, "unknown")] += 1
                sampled_paths[sequence_paths.get(resolved, "unknown")] += 1
            for category in batch.get("crop_sampling_category", []):
                sampled_crops[str(category)] += 1
            for scaled in batch.get("deployment_scaled", []):
                is_scaled = (
                    bool(scaled.item())
                    if hasattr(scaled, "item")
                    else bool(scaled)
                )
                sampled_deployment_scales[
                    "scaled" if is_scaled else "native"
                ] += 1
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                result = _unroll_student_sequence(
                    student,
                    teacher,
                    alignment,
                    spatial_loss,
                    temporal_loss,
                    sample,
                    spatial_weight=arguments.spatial_weight,
                    temporal_weight=arguments.temporal_weight,
                    gt_weight=arguments.gt_weight,
                    kd_weight=arguments.kd_weight,
                    feature_weight=arguments.feature_weight,
                    history_dropout_probability=(
                        arguments.history_dropout_probability
                        if is_training
                        else 0.0
                    ),
                )
            values = [result[name] for name in METRIC_NAMES]
            non_finite = [
                name
                for name, value in zip(METRIC_NAMES, values)
                if not bool(torch.isfinite(value.detach()).all().item())
            ]
            if non_finite:
                raise FloatingPointError(
                    f"Non-finite Student losses {non_finite} in "
                    f"{sample.get('sequence_directory', 'unknown')}"
                )
            if optimizer is not None:
                scaler.scale(result["objective_loss"]).backward()
                scaler.unscale_(optimizer)
                if arguments.gradient_clip > 0.0:
                    gradient_norm = torch.nn.utils.clip_grad_norm_(
                        trainable_parameters,
                        arguments.gradient_clip,
                    )
                else:
                    gradients = [
                        parameter.grad.detach().norm()
                        for parameter in trainable_parameters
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
                    gradient_overflows += 1
            for name, value in zip(METRIC_NAMES, values):
                totals[name] += float(value.detach().item())
            batch_count += 1
    if batch_count == 0:
        raise RuntimeError("The data loader produced no Student clips")
    metrics: dict[str, Any] = {
        name: value / batch_count for name, value in totals.items()
    }
    metrics["sampled_groups"] = dict(sorted(sampled_groups.items()))
    metrics["sampled_paths"] = dict(sorted(sampled_paths.items()))
    metrics["sampled_crop_categories"] = dict(sorted(sampled_crops.items()))
    metrics["sampled_deployment_scales"] = dict(
        sorted(sampled_deployment_scales.items())
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        divisor = 1024.0 * 1024.0
        metrics["peak_cuda_allocated_mib"] = (
            torch.cuda.max_memory_allocated(device) / divisor
        )
        metrics["peak_cuda_reserved_mib"] = (
            torch.cuda.max_memory_reserved(device) / divisor
        )
    if is_training:
        metrics["gradient_norm"] = (
            gradient_norm_total / finite_gradient_count
            if finite_gradient_count
            else 0.0
        )
        metrics["gradient_overflow_steps"] = gradient_overflows
    return metrics, batch_count


def _load_teacher(path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    # Loading the full resumable Teacher checkpoint directly onto CUDA would
    # also retain its unused AdamW state on the GPU throughout distillation.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("model") != "teacher":
        raise ValueError(f"Distillation checkpoint is not a Teacher: {path}")
    if tuple(checkpoint.get("input_channel_names", ())) != INPUT_CHANNEL_NAMES:
        raise ValueError("Teacher input channels do not match the current dataset")
    output_mode = str(checkpoint.get("arguments", {}).get("output_mode", "direct"))
    teacher = create_teacher_unet(
        int(checkpoint["base_channels"]),
        architecture=checkpoint_architecture(checkpoint),
        normalization=checkpoint_normalization(checkpoint),
        output_mode=output_mode,
    )
    teacher.load_state_dict(checkpoint["model_state_dict"])
    teacher.to(device)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    return teacher, checkpoint


def _create_losses(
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


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the compact SSR Student with KD")
    parser.add_argument("dataset_root", nargs="?", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--validation-root", type=Path, default=None)
    parser.add_argument("--output-directory", type=Path, default=Path("target/ssr_student_training"))
    parser.add_argument("--epochs", type=int, default=400)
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
    parser.add_argument("--sequence-sampling", choices=("shuffle", "scene-balanced", "scene-path-balanced"), default="scene-path-balanced")
    parser.add_argument("--crop-sampling", choices=("mask", "energy-stratified"), default="energy-stratified")
    parser.add_argument("--mask-crop-probability", type=float, default=0.6)
    parser.add_argument("--high-energy-crop-probability", type=float, default=0.3)
    parser.add_argument("--high-chroma-crop-probability", type=float, default=0.0)
    parser.add_argument("--dark-crop-probability", type=float, default=0.1)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--steps-per-epoch", type=int, default=0)
    parser.add_argument("--validation-steps", type=int, default=0)
    parser.add_argument(
        "--base-channels",
        type=int,
        default=None,
        help="Default: 16 for legacy, 8 for the paper Student",
    )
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
        help=(
            "Blend masked per-channel L1 into the paper spatial loss. "
            "Zero preserves the paper objective; 0.05 is a conservative "
            "color/energy-collapse diagnostic."
        ),
    )
    parser.add_argument(
        "--masked-chroma-weight",
        type=float,
        default=0.0,
        help="Blend masked YCoCg opponent-chroma L1 into the paper loss",
    )
    parser.add_argument(
        "--target-chroma-gain",
        type=float,
        default=0.0,
        help="Increase chroma-loss weight on saturated GT pixels",
    )
    parser.add_argument(
        "--masked-chroma-direction-weight",
        type=float,
        default=0.0,
        help="Blend target-chroma-weighted angular hue loss into the paper loss",
    )
    parser.add_argument("--vgg-weights", type=Path, default=None)
    parser.add_argument("--vgg-download-directory", type=Path, default=None)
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
    parser.add_argument("--gt-weight", type=float, default=1.0)
    parser.add_argument("--kd-weight", type=float, default=1.0)
    parser.add_argument("--feature-weight", type=float, default=1.0)
    parser.add_argument("--horizontal-flip-probability", type=float, default=0.5)
    parser.add_argument("--vertical-flip-probability", type=float, default=0.5)
    parser.add_argument("--no-rotation", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    checkpoint_mode = parser.add_mutually_exclusive_group()
    checkpoint_mode.add_argument(
        "--resume",
        type=Path,
        default=None,
        help=(
            "Continue an interrupted run, including optimizer, AMP scaler, "
            "epoch counters, best metric, and RNG state"
        ),
    )
    checkpoint_mode.add_argument(
        "--initialize-from",
        type=Path,
        default=None,
        help=(
            "Fine-tune from Student and alignment weights only; start a fresh "
            "optimizer, epoch counter, best metric, and RNG stream"
        ),
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def _validate_arguments(arguments: argparse.Namespace) -> None:
    for name in (
        "epochs",
        "clip_length",
        "clip_stride",
        "crop_size",
        "deployment_scale_factor",
        "batch_size",
        "base_channels",
        "checkpoint_every",
    ):
        if getattr(arguments, name) <= 0:
            raise ValueError(f"{name.replace('_', '-')} must be positive")
    if not arguments.teacher_checkpoint.is_file():
        raise FileNotFoundError(arguments.teacher_checkpoint)
    if arguments.resume is not None and not arguments.resume.is_file():
        raise FileNotFoundError(arguments.resume)
    if arguments.initialize_from is not None and not arguments.initialize_from.is_file():
        raise FileNotFoundError(arguments.initialize_from)
    if arguments.num_workers < 0 or arguments.steps_per_epoch < 0 or arguments.validation_steps < 0:
        raise ValueError("worker and step limits must be non-negative")
    if not 0.0 <= arguments.validation_fraction < 1.0:
        raise ValueError("validation-fraction must be in [0,1)")
    if not 0.0 <= arguments.minimum_mask_fraction <= 1.0:
        raise ValueError("minimum-mask-fraction must be in [0,1]")
    if not 0.0 <= arguments.deployment_scale_probability <= 1.0:
        raise ValueError("deployment-scale-probability must be in [0,1]")
    if not 0.0 <= arguments.horizontal_flip_probability <= 1.0:
        raise ValueError("horizontal-flip-probability must be in [0,1]")
    if not 0.0 <= arguments.vertical_flip_probability <= 1.0:
        raise ValueError("vertical-flip-probability must be in [0,1]")
    for name in ("learning_rate", "temporal_epsilon"):
        if getattr(arguments, name) <= 0.0:
            raise ValueError(f"{name.replace('_', '-')} must be positive")
    for name in ("weight_decay", "spatial_weight", "temporal_weight", "gt_weight", "kd_weight", "feature_weight"):
        if getattr(arguments, name) < 0.0:
            raise ValueError(f"{name.replace('_', '-')} must be non-negative")
    if arguments.gt_weight == 0.0 and arguments.kd_weight == 0.0:
        raise ValueError("at least one of gt-weight and kd-weight must be positive")
    if arguments.spatial_weight == 0.0 and arguments.temporal_weight == 0.0:
        raise ValueError("at least one spatiotemporal component must be positive")
    if arguments.ms_ssim_weight < 0.0 or arguments.vgg_weight < 0.0:
        raise ValueError("paper spatial component weights must be non-negative")
    auxiliary_weights = (
        arguments.masked_l1_weight,
        arguments.masked_chroma_weight,
        arguments.masked_chroma_direction_weight,
    )
    if any(value < 0.0 for value in auxiliary_weights):
        raise ValueError("masked auxiliary weights must be non-negative")
    if sum(auxiliary_weights) > 1.0:
        raise ValueError("masked auxiliary weights must sum to at most one")
    if arguments.target_chroma_gain < 0.0:
        raise ValueError("target-chroma-gain must be non-negative")
    if arguments.spatial_loss != "paper" and any(
        value > 0.0 for value in auxiliary_weights
    ):
        raise ValueError("masked auxiliary weights require --spatial-loss paper")
    if arguments.spatial_loss == "paper" and arguments.ms_ssim_weight == 0.0 and arguments.vgg_weight == 0.0:
        raise ValueError("at least one paper spatial component must be positive")
    probabilities = (
        arguments.mask_crop_probability,
        arguments.high_energy_crop_probability,
        arguments.high_chroma_crop_probability,
        arguments.dark_crop_probability,
    )
    if any(value < 0.0 for value in probabilities) or sum(probabilities) <= 0.0:
        raise ValueError("crop probabilities must be non-negative and sum above zero")
    if not 0.0 <= arguments.history_dropout_probability <= 1.0:
        raise ValueError("history-dropout-probability must be in [0,1]")
    if arguments.architecture == "legacy" and arguments.normalization != "groupnorm":
        raise ValueError("legacy architecture requires --normalization groupnorm")


def _save_checkpoint(
    path: Path,
    *,
    student: torch.nn.Module,
    alignment: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    best_validation_loss: float,
    arguments: argparse.Namespace,
    teacher_checkpoint: Path,
    teacher_hidden_channels: int,
    train_sequences: list[Path],
    validation_sequences: list[Path],
    loader_generator: torch.Generator,
    train_dataset: SsrSequenceDataset,
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model": "student",
            "architecture": student.architecture,
            "normalization": student.normalization_name,
            "activation": student.activation_name,
            "model_state_dict": student.state_dict(),
            "alignment_state_dict": alignment.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_validation_loss": best_validation_loss,
            "base_channels": arguments.base_channels,
            "feature_channels": list(student.feature_channels),
            "hidden_feature_channels": student.hidden_feature_channels,
            "teacher_hidden_feature_channels": teacher_hidden_channels,
            "teacher_checkpoint": str(teacher_checkpoint),
            "input_channel_names": INPUT_CHANNEL_NAMES,
            "arguments": _serializable_arguments(arguments),
            "train_sequences": [str(path) for path in train_sequences],
            "validation_sequences": [str(path) for path in validation_sequences],
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            "cuda_random_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "loader_generator_state": loader_generator.get_state(),
            "train_crop_rng_state": train_dataset.get_main_rng_state(),
        },
        temporary,
    )
    temporary.replace(path)


def main() -> None:
    arguments = parse_arguments()
    if arguments.base_channels is None:
        arguments.base_channels = 16 if arguments.architecture == "legacy" else 8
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
    dataset_root = arguments.dataset_root.resolve()
    validation_root = arguments.validation_root.resolve() if arguments.validation_root else dataset_root
    train_sequences, validation_sequences, split_mode = _split_sequences(
        dataset_root,
        arguments.validation_root.resolve() if arguments.validation_root else None,
        clip_length=arguments.clip_length,
        validation_fraction=arguments.validation_fraction,
        seed=arguments.seed,
    )
    train_groups = _sequence_groups(train_sequences, dataset_root)
    train_paths = _sequence_paths(train_sequences, dataset_root)
    validation_groups = _sequence_groups(validation_sequences, validation_root)
    validation_paths = _sequence_paths(validation_sequences, validation_root)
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
    validation_dataset = SsrSequenceDataset(
        validation_sequences,
        clip_length=arguments.clip_length,
        clip_stride=arguments.clip_stride,
        crop_size=arguments.crop_size,
        minimum_mask_fraction=arguments.minimum_mask_fraction,
        deployment_scale_probability=arguments.deployment_scale_probability,
        deployment_scale_factor=arguments.deployment_scale_factor,
        seed=arguments.seed + 1,
        random_crop_each_access=False,
    ) if validation_sequences else None
    generator = torch.Generator().manual_seed(arguments.seed)
    loader_options = {
        "batch_size": arguments.batch_size,
        "num_workers": arguments.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": arguments.num_workers > 0,
    }
    scene_weights, group_counts = _scene_balanced_sample_weights(train_base, train_groups)
    path_weights, _, path_counts = _scene_path_balanced_sample_weights(train_base, train_groups, train_paths)
    sampler = None
    if arguments.sequence_sampling != "shuffle":
        weights = scene_weights if arguments.sequence_sampling == "scene-balanced" else path_weights
        sampler = WeightedRandomSampler(weights, len(train_base), replacement=True, generator=generator)
    train_loader = DataLoader(train_dataset, shuffle=sampler is None, sampler=sampler, generator=generator, **loader_options)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_options) if validation_dataset else None

    teacher_path = arguments.teacher_checkpoint.resolve()
    teacher, teacher_checkpoint = _load_teacher(teacher_path, device)
    student = create_student_unet(
        arguments.base_channels,
        architecture=arguments.architecture,
        normalization=arguments.normalization,
    ).to(device)
    alignment = StudentFeatureAlignment(
        student.hidden_feature_channels,
        teacher.hidden_feature_channels,
    ).to(device)
    spatial_loss, temporal_loss = _create_losses(arguments, device)
    optimizer = torch.optim.AdamW(
        list(student.parameters()) + list(alignment.parameters()),
        lr=arguments.learning_rate,
        weight_decay=arguments.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    start_epoch = 1
    global_step = 0
    best_validation_loss = float("inf")
    if arguments.initialize_from is not None:
        checkpoint = torch.load(
            arguments.initialize_from,
            map_location=device,
            weights_only=False,
        )
        if checkpoint.get("model") != "student" or int(checkpoint["base_channels"]) != arguments.base_channels:
            raise ValueError("Initialization checkpoint does not match this Student architecture")
        if checkpoint_architecture(checkpoint) != arguments.architecture:
            raise ValueError("Initialization checkpoint uses a different Student architecture")
        if checkpoint_normalization(checkpoint) != arguments.normalization:
            raise ValueError("Initialization checkpoint uses a different normalization")
        if Path(checkpoint["teacher_checkpoint"]).resolve() != teacher_path:
            raise ValueError("Initialization checkpoint was distilled from a different Teacher")
        student.load_state_dict(checkpoint["model_state_dict"])
        alignment.load_state_dict(checkpoint["alignment_state_dict"])
        print(
            f"Fine-tune initialization={arguments.initialize_from.resolve()} "
            f"(source epoch {checkpoint.get('epoch', 'unknown')}); optimizer and metrics reset"
        )
    if arguments.resume is not None:
        checkpoint = torch.load(arguments.resume, map_location=device, weights_only=False)
        if checkpoint.get("model") != "student" or int(checkpoint["base_channels"]) != arguments.base_channels:
            raise ValueError("Resume checkpoint does not match this Student architecture")
        if checkpoint_architecture(checkpoint) != arguments.architecture:
            raise ValueError("Resume checkpoint uses a different Student architecture")
        if checkpoint_normalization(checkpoint) != arguments.normalization:
            raise ValueError("Resume checkpoint uses a different normalization")
        if Path(checkpoint["teacher_checkpoint"]).resolve() != teacher_path:
            raise ValueError("Resume checkpoint was distilled from a different Teacher")
        student.load_state_dict(checkpoint["model_state_dict"])
        alignment.load_state_dict(checkpoint["alignment_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint.get("scaler_state_dict", {}))
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint.get("global_step", 0))
        best_validation_loss = float(checkpoint.get("best_validation_loss", float("inf")))
        random.setstate(checkpoint["python_random_state"])
        np.random.set_state(checkpoint["numpy_random_state"])
        torch.set_rng_state(checkpoint["torch_random_state"].cpu())
        if torch.cuda.is_available() and checkpoint.get("cuda_random_state") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_random_state"]])
        if "loader_generator_state" in checkpoint:
            generator.set_state(checkpoint["loader_generator_state"].cpu())
        if "train_crop_rng_state" in checkpoint:
            train_base.set_main_rng_state(checkpoint["train_crop_rng_state"])

    output_directory = arguments.output_directory.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    configuration = {
        "arguments": _serializable_arguments(arguments),
        "device": str(device),
        "amp_enabled": amp_enabled,
        "student_parameter_count": student.parameter_count,
        "alignment_parameter_count": sum(p.numel() for p in alignment.parameters()),
        "teacher_parameter_count": teacher.parameter_count,
        "student_feature_channels": list(student.feature_channels),
        "teacher_feature_channels": list(teacher.feature_channels),
        "split_mode": split_mode,
        "train_sequences": [str(path) for path in train_sequences],
        "validation_sequences": [str(path) for path in validation_sequences],
        "train_clip_count": len(train_base),
        "train_group_clip_counts": group_counts,
        "train_path_clip_counts": path_counts,
        "validation_clip_count": len(validation_dataset) if validation_dataset else 0,
    }
    with (output_directory / "training_config.json").open("w", encoding="utf-8") as stream:
        json.dump(configuration, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(
        f"Student device={device}, amp={amp_enabled}, parameters={student.parameter_count:,}, "
        f"alignment={configuration['alignment_parameter_count']:,}, teacher={teacher.parameter_count:,}, "
        f"train_clips={len(train_base)}, validation_clips={configuration['validation_clip_count']}"
    )
    print(f"Teacher={teacher_path} (epoch {teacher_checkpoint.get('epoch', 'unknown')})")
    print(f"Sequence split: {split_mode}; groups={group_counts}; paths={path_counts}")

    metrics_path = output_directory / "metrics.jsonl"
    start_time = time.perf_counter()
    for epoch in range(start_epoch, arguments.epochs + 1):
        train_metrics, steps = _run_epoch(
            student, teacher, alignment, train_loader, spatial_loss, temporal_loss,
            device, arguments, optimizer=optimizer, scaler=scaler,
            maximum_steps=arguments.steps_per_epoch, sequence_groups=train_groups,
            sequence_paths=train_paths, amp_enabled=amp_enabled,
        )
        global_step += steps
        validation_metrics = None
        if validation_loader is not None:
            validation_metrics, _ = _run_epoch(
                student, teacher, alignment, validation_loader, spatial_loss,
                temporal_loss, device, arguments, optimizer=None, scaler=scaler,
                maximum_steps=arguments.validation_steps,
                sequence_groups=validation_groups, sequence_paths=validation_paths,
                amp_enabled=amp_enabled,
            )
        elapsed = time.perf_counter() - start_time
        record = {"epoch": epoch, "global_step": global_step, "elapsed_seconds": elapsed, "train": train_metrics, "validation": validation_metrics}
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        validation_text = f", val_gt={validation_metrics['gt_loss']:.6f}" if validation_metrics else ""
        print(
            f"epoch {epoch:4d}/{arguments.epochs}: objective={train_metrics['objective_loss']:.6f}, "
            f"gt={train_metrics['gt_loss']:.6f}, kd={train_metrics['kd_loss']:.6f}"
            f"{validation_text}, grad={train_metrics['gradient_norm']:.4f}, elapsed={elapsed:.1f}s"
            + (f", peak_vram={train_metrics['peak_cuda_reserved_mib']:.0f} MiB" if "peak_cuda_reserved_mib" in train_metrics else "")
            + (f", gradient_overflows={train_metrics['gradient_overflow_steps']}" if train_metrics["gradient_overflow_steps"] else "")
        )
        print(f"  kd_output={train_metrics['kd_output_loss']:.6f}, kd_feature={train_metrics['kd_feature_loss']:.6f}")
        print(
            f"  sampled groups={train_metrics['sampled_groups']}, "
            f"crops={train_metrics['sampled_crop_categories']}, "
            f"deployment={train_metrics['sampled_deployment_scales']}"
        )
        print(f"  sampled paths={train_metrics['sampled_paths']}")
        validation_value = validation_metrics["gt_loss"] if validation_metrics else train_metrics["gt_loss"]
        is_best = validation_value < best_validation_loss
        if is_best:
            best_validation_loss = validation_value
        save_arguments = dict(
            student=student, alignment=alignment, optimizer=optimizer, scaler=scaler,
            epoch=epoch, global_step=global_step,
            best_validation_loss=best_validation_loss, arguments=arguments,
            teacher_checkpoint=teacher_path,
            teacher_hidden_channels=teacher.hidden_feature_channels,
            train_sequences=train_sequences, validation_sequences=validation_sequences,
            loader_generator=generator, train_dataset=train_base,
        )
        if epoch % arguments.checkpoint_every == 0 or epoch == arguments.epochs:
            _save_checkpoint(output_directory / "student_latest.pt", **save_arguments)
        if is_best:
            _save_checkpoint(output_directory / "student_best.pt", **save_arguments)
    print(f"Training complete. best_validation_gt_loss={best_validation_loss:.6f}; outputs={output_directory}")


if __name__ == "__main__":
    main()
