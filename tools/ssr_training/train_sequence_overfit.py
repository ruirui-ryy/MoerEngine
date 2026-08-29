"""Overfit the baseline U-Net on one recurrent SSR sequence.

This script verifies the complete temporal feedback loop. At frame ``t``, the
previous network prediction is warped by both exported reprojection grids and
concatenated with the nine current-frame features. A weighted spatial and
temporal loss is evaluated over the whole clip, and gradients propagate
through every recurrent step.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

try:
    from .dataset import (
        INPUT_CHANNEL_NAMES,
        SsrSequenceDataset,
        build_recurrent_input,
        discover_sequence_directories,
    )
    from .losses import MaskedL1Loss, PaperSpatialLoss, TemporalSmapeLoss
    from .model import (
        SUPPORTED_ARCHITECTURES,
        SUPPORTED_NORMALIZATIONS,
        create_baseline_unet,
        create_teacher_unet,
    )
except ImportError:
    from dataset import (  # type: ignore[no-redef]
        INPUT_CHANNEL_NAMES,
        SsrSequenceDataset,
        build_recurrent_input,
        discover_sequence_directories,
    )
    from losses import (  # type: ignore[no-redef]
        MaskedL1Loss,
        PaperSpatialLoss,
        TemporalSmapeLoss,
    )
    from model import (  # type: ignore[no-redef]
        SUPPORTED_ARCHITECTURES,
        SUPPORTED_NORMALIZATIONS,
        create_baseline_unet,
        create_teacher_unet,
    )


DEFAULT_DATASET_ROOT = Path("target/bin/Debug/saved/ssr_dataset")
REPROJECTION_TENSOR_NAMES = {
    "ssr_reprojection_glossy",
    "ssr_reprojection_geometry",
}


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _sequence_has_reprojection_maps(sequence_directory: Path) -> bool:
    manifest_path = sequence_directory / "sequence.json"
    if not manifest_path.is_file():
        return False
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    frames = manifest.get("frames", [])
    if not frames:
        return False
    metadata_path = (
        sequence_directory
        / str(frames[0]["directory"])
        / "metadata.json"
    )
    if not metadata_path.is_file():
        return False
    with metadata_path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)
    tensor_names = {entry["name"] for entry in metadata.get("tensors", [])}
    return REPROJECTION_TENSOR_NAMES.issubset(tensor_names)


def _resolve_sequence_directory(path: Path) -> Path:
    if (path / "sequence.json").is_file():
        if not _sequence_has_reprojection_maps(path):
            raise ValueError(
                f"{path} does not contain the two recurrent reprojection maps"
            )
        return path
    candidates = [
        directory
        for directory in discover_sequence_directories(path)
        if _sequence_has_reprojection_maps(directory)
    ]
    if not candidates:
        raise ValueError(f"No recurrent SSR sequences were found below {path}")
    return max(candidates, key=lambda directory: directory.name)


def _move_sample_to_device(
    sample: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    return {
        key: value.to(device)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in sample.items()
    }


def _unroll_sequence(
    model: torch.nn.Module,
    spatial_loss_function: torch.nn.Module,
    temporal_loss_function: TemporalSmapeLoss,
    sample: dict[str, Any],
    *,
    spatial_weight: float,
    temporal_weight: float,
    history_dropout_probability: float = 0.0,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
]:
    current = sample["current"]
    target = sample["target"]
    mask = sample["mask"]
    if current.ndim == 4:
        current = current.unsqueeze(0)
        target = target.unsqueeze(0)
        mask = mask.unsqueeze(0)
        glossy_grid = sample["glossy_grid"].unsqueeze(0)
        geometry_grid = sample["geometry_grid"].unsqueeze(0)
        glossy_valid = sample["glossy_valid"].unsqueeze(0)
        geometry_valid = sample["geometry_valid"].unsqueeze(0)
    elif current.ndim == 5:
        glossy_grid = sample["glossy_grid"]
        geometry_grid = sample["geometry_grid"]
        glossy_valid = sample["glossy_valid"]
        geometry_valid = sample["geometry_valid"]
    else:
        raise ValueError(
            "Sequence current tensor must use [T,C,H,W] or [B,T,C,H,W], "
            f"got {tuple(current.shape)}"
        )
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
    frame_losses: list[torch.Tensor] = []
    frame_ms_ssim_losses: list[torch.Tensor] = []
    frame_vgg_losses: list[torch.Tensor] = []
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
        prediction = model(recurrent_input)
        frame_target = target[:, frame_index]
        frame_mask = mask[:, frame_index]
        if isinstance(spatial_loss_function, PaperSpatialLoss):
            frame_loss, frame_ms_ssim, frame_vgg = (
                spatial_loss_function.components(
                    prediction,
                    frame_target,
                    frame_mask,
                )
            )
        else:
            frame_loss = spatial_loss_function(
                prediction,
                frame_target,
                frame_mask,
            )
            frame_ms_ssim = prediction.sum() * 0.0
            frame_vgg = prediction.sum() * 0.0
        recurrent_inputs.append(recurrent_input)
        predictions.append(prediction)
        frame_losses.append(frame_loss)
        frame_ms_ssim_losses.append(frame_ms_ssim)
        frame_vgg_losses.append(frame_vgg)
        # Intentionally do not detach. Later-frame losses train earlier
        # predictions through both differentiable reprojection paths.
        previous_prediction = prediction

    spatial_loss = torch.stack(frame_losses).mean()
    ms_ssim_loss = torch.stack(frame_ms_ssim_losses).mean()
    vgg_loss = torch.stack(frame_vgg_losses).mean()
    prediction_sequence = torch.stack(predictions, dim=1)
    temporal_loss = temporal_loss_function(
        prediction_sequence,
        target,
        mask,
    )
    total_loss = spatial_weight * spatial_loss + temporal_weight * temporal_loss
    return (
        total_loss,
        spatial_loss,
        temporal_loss,
        ms_ssim_loss,
        vgg_loss,
        predictions,
        recurrent_inputs,
        frame_losses,
    )


def _evaluate_sequence(
    model: torch.nn.Module,
    spatial_loss_function: torch.nn.Module,
    temporal_loss_function: TemporalSmapeLoss,
    sample: dict[str, Any],
    *,
    spatial_weight: float,
    temporal_weight: float,
) -> tuple[
    float,
    float,
    float,
    float,
    float,
    list[float],
    list[torch.Tensor],
    list[torch.Tensor],
]:
    model.eval()
    with torch.no_grad():
        (
            total_loss,
            spatial_loss,
            temporal_loss,
            ms_ssim_loss,
            vgg_loss,
            predictions,
            recurrent_inputs,
            frame_losses,
        ) = _unroll_sequence(
            model,
            spatial_loss_function,
            temporal_loss_function,
            sample,
            spatial_weight=spatial_weight,
            temporal_weight=temporal_weight,
        )
    return (
        float(total_loss.item()),
        float(spatial_loss.item()),
        float(temporal_loss.item()),
        float(ms_ssim_loss.item()),
        float(vgg_loss.item()),
        [float(value.item()) for value in frame_losses],
        predictions,
        recurrent_inputs,
    )


def _to_rgb_image(value: torch.Tensor) -> Image.Image:
    chw = value.detach().float().cpu().numpy()
    hwc = np.clip(chw[:3].transpose(1, 2, 0), 0.0, 1.0)
    return Image.fromarray(np.rint(hwc * 255.0).astype(np.uint8), mode="RGB")


def _to_mask_image(value: torch.Tensor) -> Image.Image:
    mask = value.detach().float().cpu().numpy()
    if mask.ndim == 3:
        mask = mask[0]
    pixels = np.rint(np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(
        np.repeat(pixels[..., None], 3, axis=2),
        mode="RGB",
    )


def _titled(image: Image.Image, title: str) -> Image.Image:
    title_height = 28
    result = Image.new("RGB", (image.width, image.height + title_height), "white")
    result.paste(image, (0, title_height))
    ImageDraw.Draw(result).text((8, 7), title, fill="black")
    return result


def _save_frame_preview(
    path: Path,
    *,
    current: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    recurrent_input: torch.Tensor,
    prediction: torch.Tensor,
    frame_index: int,
    frame_loss: float,
) -> None:
    masked_prediction = prediction * mask
    absolute_error = (prediction - target).abs() * mask
    entries = (
        ("Noisy SSR", _to_rgb_image(current[0:3])),
        ("Glossy Feedback", _to_rgb_image(recurrent_input[9:12])),
        ("Geometry Feedback", _to_rgb_image(recurrent_input[12:15])),
        ("Ground Truth", _to_rgb_image(target)),
        ("Prediction", _to_rgb_image(prediction)),
        ("Masked Prediction", _to_rgb_image(masked_prediction)),
        ("Absolute Error x4", _to_rgb_image(absolute_error * 4.0)),
        ("Reflection Mask", _to_mask_image(mask)),
    )
    tile_width = entries[0][1].width
    tile_height = entries[0][1].height + 28
    canvas = Image.new("RGB", (tile_width * 4, tile_height * 2), "white")
    for index, (title, image) in enumerate(entries):
        tile = _titled(
            image,
            f"{title} - frame {frame_index:02d}, loss {frame_loss:.5f}",
        )
        canvas.paste(
            tile,
            ((index % 4) * tile_width, (index // 4) * tile_height),
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _save_sequence_previews(
    output_directory: Path,
    stage: str,
    sample: dict[str, Any],
    predictions: list[torch.Tensor],
    recurrent_inputs: list[torch.Tensor],
    frame_losses: list[float],
) -> None:
    stage_directory = output_directory / f"preview_{stage}"
    for frame_index, (prediction, recurrent_input, frame_loss) in enumerate(
        zip(predictions, recurrent_inputs, frame_losses)
    ):
        _save_frame_preview(
            stage_directory / f"frame_{frame_index:04d}.png",
            current=sample["current"][frame_index],
            target=sample["target"][frame_index],
            mask=sample["mask"][frame_index],
            recurrent_input=recurrent_input[0],
            prediction=prediction[0],
            frame_index=frame_index,
            frame_loss=frame_loss,
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overfit the baseline U-Net on one recurrent SSR clip"
    )
    parser.add_argument(
        "sequence_directory",
        nargs="?",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=(
            "Sequence directory or dataset root. A dataset root selects its "
            "newest sequence containing reprojection maps."
        ),
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument(
        "--clip-length",
        type=int,
        default=0,
        help="Frames per clip; 0 uses the complete selected sequence",
    )
    parser.add_argument("--clip-index", type=int, default=0)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--minimum-mask-fraction", type=float, default=0.05)
    parser.add_argument(
        "--model",
        choices=("baseline", "teacher"),
        default="baseline",
        help="Shared baseline U-Net or the paper's dual-stream teacher",
    )
    parser.add_argument(
        "--base-channels",
        type=int,
        default=None,
        help="Base width (default: 16 baseline, 64 teacher)",
    )
    parser.add_argument(
        "--architecture", choices=SUPPORTED_ARCHITECTURES, default="legacy"
    )
    parser.add_argument(
        "--normalization", choices=SUPPORTED_NORMALIZATIONS, default=None
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument(
        "--spatial-loss",
        choices=("paper", "l1"),
        default="paper",
        help="Paper MS-SSIM/VGG loss or lightweight masked-L1 debugging loss",
    )
    parser.add_argument("--ms-ssim-weight", type=float, default=0.9)
    parser.add_argument("--vgg-weight", type=float, default=0.1)
    parser.add_argument(
        "--vgg-weights",
        type=Path,
        default=None,
        help="Optional local torchvision-compatible VGG19 checkpoint",
    )
    parser.add_argument(
        "--vgg-download-directory",
        type=Path,
        default=None,
        help="VGG19 cache directory (default: persistent PyTorch hub cache)",
    )
    parser.add_argument(
        "--spatial-weight",
        type=float,
        default=0.9,
        help="Weight of the masked-L1 spatial proxy",
    )
    parser.add_argument(
        "--temporal-weight",
        type=float,
        default=0.1,
        help="Weight of temporal SMAPE",
    )
    parser.add_argument(
        "--temporal-epsilon",
        type=float,
        default=1e-3,
        help="Denominator epsilon used by temporal SMAPE",
    )
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device such as auto, cpu, or cuda",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=None,
        help="Output directory (default: <sequence>/recurrent_overfit)",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if arguments.normalization is None:
        arguments.normalization = (
            "groupnorm" if arguments.architecture == "legacy" else "none"
        )
    if arguments.steps <= 0:
        raise ValueError("steps must be positive")
    if arguments.clip_length < 0:
        raise ValueError("clip-length must be non-negative")
    if arguments.clip_index < 0:
        raise ValueError("clip-index must be non-negative")
    if arguments.crop_size <= 0:
        raise ValueError("crop-size must be positive")
    if arguments.base_channels is not None and arguments.base_channels <= 0:
        raise ValueError("base-channels must be positive")
    if arguments.log_interval <= 0:
        raise ValueError("log-interval must be positive")
    if arguments.spatial_weight < 0.0 or arguments.temporal_weight < 0.0:
        raise ValueError("loss weights must be non-negative")
    if arguments.spatial_weight == 0.0 and arguments.temporal_weight == 0.0:
        raise ValueError("at least one loss weight must be positive")
    if arguments.temporal_epsilon <= 0.0:
        raise ValueError("temporal-epsilon must be positive")
    if arguments.ms_ssim_weight < 0.0 or arguments.vgg_weight < 0.0:
        raise ValueError("MS-SSIM and VGG weights must be non-negative")
    if (
        arguments.spatial_loss == "paper"
        and arguments.ms_ssim_weight == 0.0
        and arguments.vgg_weight == 0.0
    ):
        raise ValueError("at least one paper spatial component must be enabled")
    if arguments.vgg_weights is not None and not arguments.vgg_weights.is_file():
        raise FileNotFoundError(arguments.vgg_weights)

    random.seed(arguments.seed)
    np.random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(arguments.seed)

    sequence_directory = _resolve_sequence_directory(
        arguments.sequence_directory.resolve()
    )
    clip_length = arguments.clip_length or None
    dataset = SsrSequenceDataset(
        sequence_directory,
        clip_length=clip_length,
        crop_size=arguments.crop_size,
        minimum_mask_fraction=arguments.minimum_mask_fraction,
        seed=arguments.seed,
    )
    if arguments.clip_index >= len(dataset):
        raise IndexError(
            f"clip-index {arguments.clip_index} is outside [0,{len(dataset) - 1}]"
        )

    device = _select_device(arguments.device)
    sample = _move_sample_to_device(dataset[arguments.clip_index], device)
    output_directory = (
        arguments.output_directory
        if arguments.output_directory is not None
        else sequence_directory / "recurrent_overfit"
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    base_channels = (
        arguments.base_channels
        if arguments.base_channels is not None
        else 64
        if arguments.model == "teacher"
        else 16
    )
    model = (
        create_teacher_unet(
            base_channels,
            architecture=arguments.architecture,
            normalization=arguments.normalization,
        )
        if arguments.model == "teacher"
        else create_baseline_unet(base_channels)
    ).to(device)
    if arguments.spatial_loss == "paper":
        spatial_loss_function: torch.nn.Module = PaperSpatialLoss(
            ms_ssim_weight=arguments.ms_ssim_weight,
            vgg_weight=arguments.vgg_weight,
            vgg_weights_path=arguments.vgg_weights,
            vgg_download_directory=arguments.vgg_download_directory,
        ).to(device)
    else:
        spatial_loss_function = MaskedL1Loss()
    temporal_loss_function = TemporalSmapeLoss(arguments.temporal_epsilon)
    uses_vgg = (
        arguments.spatial_loss == "paper"
        and arguments.vgg_weight > 0.0
    )
    vgg_weights_description = (
        str(arguments.vgg_weights.resolve())
        if uses_vgg and arguments.vgg_weights is not None
        else "official_vgg19_dcbb9e9d"
        if uses_vgg
        else None
    )
    vgg_feature_layers = (
        ["relu1_2", "relu2_2", "relu3_4", "relu4_4"]
        if uses_vgg
        else []
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=arguments.learning_rate,
        weight_decay=arguments.weight_decay,
    )

    (
        initial_loss,
        initial_spatial_loss,
        initial_temporal_loss,
        initial_ms_ssim_loss,
        initial_vgg_loss,
        initial_frame_losses,
        initial_predictions,
        initial_inputs,
    ) = _evaluate_sequence(
        model,
        spatial_loss_function,
        temporal_loss_function,
        sample,
        spatial_weight=arguments.spatial_weight,
        temporal_weight=arguments.temporal_weight,
    )
    _save_sequence_previews(
        output_directory,
        "initial",
        sample,
        initial_predictions,
        initial_inputs,
        initial_frame_losses,
    )

    frame_count = int(sample["current"].shape[0])
    mask_ratios = [
        float(sample["mask"][index].mean().item())
        for index in range(frame_count)
    ]
    print(f"Loading {sequence_directory}")
    print(
        f"Device={device}, model={arguments.model}, frames={frame_count}, "
        f"parameters={model.parameter_count:,}, "
        f"crop_origin={sample['crop_origin']}"
    )
    print(
        "Mask ratios: "
        + ", ".join(f"{value:.2%}" for value in mask_ratios)
    )
    print(
        f"Initial loss: total={initial_loss:.6f}, "
        f"spatial={initial_spatial_loss:.6f}, "
        f"temporal={initial_temporal_loss:.6f}, "
        f"ms_ssim={initial_ms_ssim_loss:.6f}, "
        f"vgg={initial_vgg_loss:.6f} "
        f"(frames: {', '.join(f'{value:.6f}' for value in initial_frame_losses)})"
    )

    history: list[dict[str, Any]] = [
        {
            "step": 0,
            "loss": initial_loss,
            "spatial_loss": initial_spatial_loss,
            "temporal_loss": initial_temporal_loss,
            "ms_ssim_loss": initial_ms_ssim_loss,
            "vgg_loss": initial_vgg_loss,
            "frame_losses": initial_frame_losses,
        }
    ]
    start_time = time.perf_counter()
    for step in range(1, arguments.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        (
            loss,
            spatial_loss,
            temporal_loss,
            ms_ssim_loss,
            vgg_loss,
            _,
            _,
            frame_losses,
        ) = _unroll_sequence(
            model,
            spatial_loss_function,
            temporal_loss_function,
            sample,
            spatial_weight=arguments.spatial_weight,
            temporal_weight=arguments.temporal_weight,
        )
        loss.backward()
        if arguments.gradient_clip > 0.0:
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                arguments.gradient_clip,
            )
        else:
            gradient_norm = torch.linalg.vector_norm(
                torch.stack(
                    [
                        parameter.grad.detach().norm()
                        for parameter in model.parameters()
                        if parameter.grad is not None
                    ]
                )
            )
        optimizer.step()

        if step % arguments.log_interval == 0 or step == arguments.steps:
            elapsed = time.perf_counter() - start_time
            loss_value = float(loss.item())
            frame_loss_values = [
                float(value.item()) for value in frame_losses
            ]
            history.append(
                {
                    "step": step,
                    "loss": loss_value,
                    "spatial_loss": float(spatial_loss.item()),
                    "temporal_loss": float(temporal_loss.item()),
                    "ms_ssim_loss": float(ms_ssim_loss.item()),
                    "vgg_loss": float(vgg_loss.item()),
                    "frame_losses": frame_loss_values,
                    "gradient_norm": float(gradient_norm),
                    "elapsed_seconds": elapsed,
                }
            )
            print(
                f"step {step:5d}/{arguments.steps}: "
                f"total={loss_value:.6f}, "
                f"spatial={float(spatial_loss.item()):.6f}, "
                f"temporal={float(temporal_loss.item()):.6f}, "
                f"ms_ssim={float(ms_ssim_loss.item()):.6f}, "
                f"vgg={float(vgg_loss.item()):.6f}, "
                f"grad={float(gradient_norm):.4f}, "
                f"elapsed={elapsed:.1f}s"
            )

    (
        final_loss,
        final_spatial_loss,
        final_temporal_loss,
        final_ms_ssim_loss,
        final_vgg_loss,
        final_frame_losses,
        final_predictions,
        final_inputs,
    ) = _evaluate_sequence(
        model,
        spatial_loss_function,
        temporal_loss_function,
        sample,
        spatial_weight=arguments.spatial_weight,
        temporal_weight=arguments.temporal_weight,
    )
    elapsed_seconds = time.perf_counter() - start_time
    _save_sequence_previews(
        output_directory,
        "final",
        sample,
        final_predictions,
        final_inputs,
        final_frame_losses,
    )

    checkpoint_path = output_directory / f"{arguments.model}_unet_sequence_overfit.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": arguments.steps,
            "input_channel_names": INPUT_CHANNEL_NAMES,
            "input_channels": 15,
            "output_channels": 3,
            "model": arguments.model,
            "architecture": getattr(model, "architecture", "legacy"),
            "normalization": getattr(model, "normalization_name", "groupnorm"),
            "base_channels": base_channels,
            "hidden_feature_channels": getattr(
                model,
                "hidden_feature_channels",
                base_channels,
            ),
            "feature_channels": list(model.feature_channels),
            "sequence_directory": str(sequence_directory),
            "frame_directories": sample["frame_directories"],
            "crop_origin": list(sample["crop_origin"]),
            "initial_loss": initial_loss,
            "initial_spatial_loss": initial_spatial_loss,
            "initial_temporal_loss": initial_temporal_loss,
            "initial_ms_ssim_loss": initial_ms_ssim_loss,
            "initial_vgg_loss": initial_vgg_loss,
            "final_loss": final_loss,
            "final_spatial_loss": final_spatial_loss,
            "final_temporal_loss": final_temporal_loss,
            "final_ms_ssim_loss": final_ms_ssim_loss,
            "final_vgg_loss": final_vgg_loss,
            "spatial_loss": arguments.spatial_loss,
            "ms_ssim_weight": arguments.ms_ssim_weight,
            "vgg_weight": arguments.vgg_weight,
            "vgg_weights": vgg_weights_description,
            "vgg_feature_layers": vgg_feature_layers,
            "spatial_weight": arguments.spatial_weight,
            "temporal_loss": "masked_smape",
            "temporal_weight": arguments.temporal_weight,
            "temporal_epsilon": arguments.temporal_epsilon,
        },
        checkpoint_path,
    )

    log: dict[str, Any] = {
        "sequence_directory": str(sequence_directory),
        "frame_directories": sample["frame_directories"],
        "device": str(device),
        "steps": arguments.steps,
        "clip_length": frame_count,
        "clip_index": arguments.clip_index,
        "crop_size": arguments.crop_size,
        "crop_origin": list(sample["crop_origin"]),
        "mask_ratios": mask_ratios,
        "minimum_mask_fraction": arguments.minimum_mask_fraction,
        "model": arguments.model,
        "architecture": getattr(model, "architecture", "legacy"),
        "normalization": getattr(model, "normalization_name", "groupnorm"),
        "base_channels": base_channels,
        "hidden_feature_channels": getattr(
            model,
            "hidden_feature_channels",
            base_channels,
        ),
        "feature_channels": list(model.feature_channels),
        "parameter_count": model.parameter_count,
        "learning_rate": arguments.learning_rate,
        "weight_decay": arguments.weight_decay,
        "gradient_clip": arguments.gradient_clip,
        "spatial_loss": arguments.spatial_loss,
        "ms_ssim_weight": arguments.ms_ssim_weight,
        "vgg_weight": arguments.vgg_weight,
        "vgg_weights": vgg_weights_description,
        "vgg_feature_layers": vgg_feature_layers,
        "spatial_weight": arguments.spatial_weight,
        "temporal_loss": "masked_smape",
        "temporal_weight": arguments.temporal_weight,
        "temporal_epsilon": arguments.temporal_epsilon,
        "initial_loss": initial_loss,
        "initial_spatial_loss": initial_spatial_loss,
        "initial_temporal_loss": initial_temporal_loss,
        "initial_ms_ssim_loss": initial_ms_ssim_loss,
        "initial_vgg_loss": initial_vgg_loss,
        "initial_frame_losses": initial_frame_losses,
        "final_loss": final_loss,
        "final_spatial_loss": final_spatial_loss,
        "final_temporal_loss": final_temporal_loss,
        "final_ms_ssim_loss": final_ms_ssim_loss,
        "final_vgg_loss": final_vgg_loss,
        "final_frame_losses": final_frame_losses,
        "elapsed_seconds": elapsed_seconds,
        "history": history,
    }
    with (output_directory / "training_log.json").open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(log, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    print(
        f"Final loss: total={final_loss:.6f}, "
        f"spatial={final_spatial_loss:.6f}, "
        f"temporal={final_temporal_loss:.6f}, "
        f"ms_ssim={final_ms_ssim_loss:.6f}, "
        f"vgg={final_vgg_loss:.6f}"
    )
    print(f"Loss ratio: {final_loss / max(initial_loss, 1e-8):.4f}")
    print(f"Wrote checkpoint, previews, and log to {output_directory.resolve()}")


if __name__ == "__main__":
    main()
