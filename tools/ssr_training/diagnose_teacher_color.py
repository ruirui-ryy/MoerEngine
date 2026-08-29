"""Diagnose neural SSR color response and recurrent-history dependence."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

try:
    from .dataset import INPUT_CHANNEL_NAMES, SsrSequenceDataset
    from .model import (
        checkpoint_architecture,
        checkpoint_normalization,
        create_student_unet,
        create_teacher_unet,
    )
except ImportError:
    from dataset import INPUT_CHANNEL_NAMES, SsrSequenceDataset  # type: ignore[no-redef]
    from model import (  # type: ignore[no-redef]
        checkpoint_architecture,
        checkpoint_normalization,
        create_student_unet,
        create_teacher_unet,
    )


HISTORY_MODES = (
    "recurrent",
    "zero_all",
    "zero_glossy",
    "zero_geometry",
    "stale_frame",
    "foreign_sequence",
)


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def _checkpoint_argument(checkpoint: dict[str, Any], name: str, fallback: Any) -> Any:
    return checkpoint.get("arguments", {}).get(name, fallback)


def load_checkpoint_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_kind = str(checkpoint.get("model", ""))
    if model_kind not in ("teacher", "student"):
        raise ValueError(f"Checkpoint is not a Teacher or Student: {checkpoint_path}")
    if tuple(checkpoint.get("input_channel_names", ())) != INPUT_CHANNEL_NAMES:
        raise ValueError("Checkpoint input channels do not match the current dataset")
    output_mode = str(_checkpoint_argument(checkpoint, "output_mode", "direct"))
    base_channels = int(checkpoint["base_channels"])
    architecture = checkpoint_architecture(checkpoint)
    normalization = checkpoint_normalization(checkpoint)
    if model_kind == "teacher":
        model = create_teacher_unet(
            base_channels,
            architecture=architecture,
            normalization=normalization,
            output_mode=output_mode,
        )
    else:
        if output_mode != "direct":
            raise ValueError("Student checkpoints currently require direct output mode")
        model = create_student_unet(
            base_channels,
            architecture=architecture,
            normalization=normalization,
        )
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except RuntimeError as error:
        raise ValueError(
            "Checkpoint tensor shapes do not match the legacy architecture "
            f"selected by model={model_kind!r}, base_channels={base_channels}"
        ) from error
    model.to(device).eval()
    return model, checkpoint


def _move_sample(sample: dict[str, Any], device: torch.device) -> dict[str, Any]:
    sequence_tensor_names = {
        "current",
        "target",
        "mask",
        "glossy_grid",
        "geometry_grid",
        "glossy_valid",
        "geometry_valid",
    }
    return {
        key: value.unsqueeze(0).to(device)
        if key in sequence_tensor_names and isinstance(value, torch.Tensor)
        else value.to(device)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in sample.items()
    }


def _warp(source: torch.Tensor, grid: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return F.grid_sample(
        source,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ) * valid


def unroll_history_mode(
    model: torch.nn.Module,
    sample: dict[str, Any],
    mode: str,
    *,
    foreign_predictions: Sequence[torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Run one clip with an explicit recurrent-history intervention."""

    if mode not in HISTORY_MODES:
        raise ValueError(f"Unsupported history mode {mode!r}")
    current = sample["current"]
    batch_size, frame_count = current.shape[:2]
    previous = torch.zeros(
        (batch_size, 3, *current.shape[-2:]),
        dtype=current.dtype,
        device=current.device,
    )
    first_prediction: torch.Tensor | None = None
    predictions: list[torch.Tensor] = []
    recurrent_inputs: list[torch.Tensor] = []
    for frame_index in range(frame_count):
        history_source = previous
        if mode == "stale_frame" and first_prediction is not None:
            history_source = first_prediction
        elif mode == "foreign_sequence" and frame_index > 0:
            if foreign_predictions is None or len(foreign_predictions) < frame_index:
                raise ValueError("foreign_sequence requires aligned donor predictions")
            history_source = foreign_predictions[frame_index - 1]

        glossy = _warp(
            history_source,
            sample["glossy_grid"][:, frame_index],
            sample["glossy_valid"][:, frame_index],
        )
        geometry = _warp(
            history_source,
            sample["geometry_grid"][:, frame_index],
            sample["geometry_valid"][:, frame_index],
        )
        if mode in ("zero_all", "zero_glossy"):
            glossy = torch.zeros_like(glossy)
        if mode in ("zero_all", "zero_geometry"):
            geometry = torch.zeros_like(geometry)
        recurrent_input = torch.cat((current[:, frame_index], glossy, geometry), dim=1)
        prediction = model(recurrent_input)
        if first_prediction is None:
            first_prediction = prediction
        predictions.append(prediction)
        recurrent_inputs.append(recurrent_input)
        previous = prediction
    return predictions, recurrent_inputs


def _opponent(value: torch.Tensor) -> torch.Tensor:
    red, green, blue = value.unbind(dim=1)
    return torch.stack(
        (0.5 * (red - blue), 0.5 * green - 0.25 * (red + blue)), dim=1
    )


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> float | None:
    denominator = mask.sum()
    if float(denominator.item()) <= 0.0:
        return None
    return float((value * mask).sum().div(denominator).item())


def _masked_l1(
    first: torch.Tensor, second: torch.Tensor, mask: torch.Tensor
) -> float | None:
    expanded = mask.expand(-1, first.shape[1], -1, -1)
    return _masked_mean((first - second).abs(), expanded)


def frame_color_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    raw: torch.Tensor,
    glossy_history: torch.Tensor,
    geometry_history: torch.Tensor,
    mask: torch.Tensor,
    glossy_valid: torch.Tensor,
    geometry_valid: torch.Tensor,
    *,
    minimum_target_chroma: float = 0.01,
    epsilon: float = 1e-4,
) -> dict[str, float | None]:
    prediction = prediction.float()
    target = target.float()
    raw = raw.float()
    mask = mask.float().clamp(0.0, 1.0)
    luminance_weights = prediction.new_tensor((0.2126, 0.7152, 0.0722)).view(
        1, 3, 1, 1
    )
    prediction_luminance = (prediction * luminance_weights).sum(dim=1, keepdim=True)
    target_luminance = (target * luminance_weights).sum(dim=1, keepdim=True)
    prediction_chroma = _opponent(prediction)
    target_chroma = _opponent(target)
    raw_chroma = _opponent(raw)
    prediction_magnitude = prediction_chroma.square().sum(dim=1, keepdim=True).sqrt()
    target_magnitude = target_chroma.square().sum(dim=1, keepdim=True).sqrt()

    target_luminance_mean = _masked_mean(target_luminance, mask)
    prediction_luminance_mean = _masked_mean(prediction_luminance, mask)
    target_chroma_mean = _masked_mean(target_magnitude, mask)
    prediction_chroma_mean = _masked_mean(prediction_magnitude, mask)
    hue_weight = mask * (target_magnitude >= minimum_target_chroma) * target_magnitude

    def unit(value: torch.Tensor) -> torch.Tensor:
        return value / value.square().sum(dim=1, keepdim=True).sqrt().clamp_min(epsilon)

    target_unit = unit(target_chroma)
    prediction_unit = unit(prediction_chroma)
    raw_unit = unit(raw_chroma)
    hue_cosine = _masked_mean(
        (prediction_unit * target_unit).sum(dim=1, keepdim=True), hue_weight
    )
    raw_hue_cosine = _masked_mean(
        (raw_unit * target_unit).sum(dim=1, keepdim=True), hue_weight
    )
    concentration: float | None = None
    if float(hue_weight.sum().item()) > 0.0:
        mean_direction = (prediction_unit * hue_weight).sum(dim=(0, 2, 3))
        mean_direction = mean_direction / hue_weight.sum()
        concentration = float(mean_direction.norm().item())

    def ratio(numerator: float | None, denominator: float | None) -> float | None:
        if numerator is None or denominator is None or denominator <= 1e-8:
            return None
        return numerator / denominator

    return {
        "prediction_target_l1": _masked_l1(prediction, target, mask),
        "raw_target_l1": _masked_l1(raw, target, mask),
        "prediction_glossy_history_l1": _masked_l1(
            prediction, glossy_history.float(), mask * glossy_valid.float()
        ),
        "prediction_geometry_history_l1": _masked_l1(
            prediction, geometry_history.float(), mask * geometry_valid.float()
        ),
        "prediction_luminance": prediction_luminance_mean,
        "target_luminance": target_luminance_mean,
        "luminance_retention": ratio(prediction_luminance_mean, target_luminance_mean),
        "prediction_chroma": prediction_chroma_mean,
        "target_chroma": target_chroma_mean,
        "chroma_retention": ratio(prediction_chroma_mean, target_chroma_mean),
        "prediction_target_hue_cosine": hue_cosine,
        "raw_target_hue_cosine": raw_hue_cosine,
        "prediction_hue_concentration": concentration,
    }


def _mean_optional(records: Sequence[dict[str, Any]], name: str) -> float | None:
    values = [float(record[name]) for record in records if record.get(name) is not None]
    return sum(values) / len(values) if values else None


def summarize_history_mode(
    sample: dict[str, Any],
    predictions: Sequence[torch.Tensor],
    recurrent_inputs: Sequence[torch.Tensor],
) -> dict[str, Any]:
    frame_records = []
    for index, (prediction, recurrent_input) in enumerate(zip(predictions, recurrent_inputs)):
        record = frame_color_metrics(
            prediction,
            sample["target"][:, index],
            sample["current"][:, index, 0:3],
            recurrent_input[:, 9:12],
            recurrent_input[:, 12:15],
            sample["mask"][:, index],
            sample["glossy_valid"][:, index],
            sample["geometry_valid"][:, index],
        )
        record["frame_index"] = index
        frame_records.append(record)
    names = tuple(name for name in frame_records[0] if name != "frame_index")
    return {
        "aggregate": {name: _mean_optional(frame_records, name) for name in names},
        "frames": frame_records,
    }


def _tensor_stats(value: torch.Tensor) -> dict[str, Any]:
    value = value.detach().float()
    return {
        "mean": float(value.mean().item()),
        "rms": float(value.square().mean().sqrt().item()),
        "standard_deviation": float(value.std(unbiased=False).item()),
        "channel_means": [float(item) for item in value.mean(dim=(0, 2, 3)).cpu().tolist()],
    }


def _first_radiance_normalization(model: torch.nn.Module) -> torch.nn.Module | None:
    encoder = getattr(model, "radiance_history_encoder", None)
    if encoder is None:
        encoder = getattr(model, "encoder", None)
    if encoder is None:
        return None
    blocks = getattr(encoder, "blocks", None)
    if blocks is not None and len(blocks) > 0:
        return blocks[0].depthwise_normalization
    for module in encoder.input_block.modules():
        if isinstance(module, torch.nn.GroupNorm):
            return module
    return None


def synthetic_color_probe(
    model: torch.nn.Module,
    sample: dict[str, Any],
    levels: Sequence[float],
) -> dict[str, Any]:
    """Probe RGB and energy sensitivity with identical geometry/history."""

    frame = sample["current"][:, 0].clone()
    mask = sample["mask"][:, 0].float()
    normalization = _first_radiance_normalization(model)
    captured: dict[str, torch.Tensor] = {}

    def before_norm(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        captured["pre_group_norm"] = inputs[0].detach()

    def after_norm(
        _module: torch.nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        captured["post_group_norm"] = output.detach()

    handles = []
    if normalization is not None:
        handles = [
            normalization.register_forward_pre_hook(before_norm),
            normalization.register_forward_hook(after_norm),
        ]
    records = []
    try:
        for level in levels:
            for channel, color_name in enumerate(("red", "green", "blue")):
                synthetic = frame.clone()
                synthetic[:, 0:3] = 0.0
                synthetic[:, channel : channel + 1] = float(level) * mask
                recurrent_input = torch.cat(
                    (synthetic, torch.zeros_like(synthetic[:, 0:6])), dim=1
                )
                captured.clear()
                output = model(recurrent_input).float()
                output_rgb = [
                    _masked_mean(output[:, index : index + 1], mask)
                    for index in range(3)
                ]
                opponent_magnitude = _opponent(output).square().sum(
                    dim=1, keepdim=True
                ).sqrt()
                records.append(
                    {
                        "input_color": color_name,
                        "input_level": float(level),
                        "output_rgb": output_rgb,
                        "output_chroma": _masked_mean(opponent_magnitude, mask),
                        "pre_group_norm": (
                            _tensor_stats(captured["pre_group_norm"])
                            if "pre_group_norm" in captured else None
                        ),
                        "post_group_norm": (
                            _tensor_stats(captured["post_group_norm"])
                            if "post_group_norm" in captured else None
                        ),
                    }
                )
    finally:
        for handle in handles:
            handle.remove()

    by_level: dict[str, Any] = {}
    for level in levels:
        selected = [record for record in records if record["input_level"] == level]
        output_vectors = torch.tensor([record["output_rgb"] for record in selected])
        pairwise = []
        for first in range(3):
            for second in range(first + 1, 3):
                pairwise.append(
                    float((output_vectors[first] - output_vectors[second]).abs().mean())
                )
        by_level[str(level)] = {
            "mean_pairwise_output_rgb_l1": sum(pairwise) / len(pairwise),
            "records": selected,
        }
    return {
        "normalization": getattr(model, "normalization_name", "unknown"),
        "group_norm_present": isinstance(normalization, torch.nn.GroupNorm),
        "levels": by_level,
    }


def _input_contract_summary(sample: dict[str, Any]) -> dict[str, Any]:
    current = sample["current"].float()
    return {
        "input_channel_names": list(INPUT_CHANNEL_NAMES),
        "current_minimums": current.amin(dim=(0, 1, 3, 4)).cpu().tolist(),
        "current_maximums": current.amax(dim=(0, 1, 3, 4)).cpu().tolist(),
        "current_means": current.mean(dim=(0, 1, 3, 4)).cpu().tolist(),
        "target_minimum": float(sample["target"].min().item()),
        "target_maximum": float(sample["target"].max().item()),
        "reflection_mask_fraction": float(sample["mask"].float().mean().item()),
        "reflection_mask_is_network_input": False,
        "color_domain": "Reinhard LDR when checkpoint apply_reinhard is true",
        "history_domain": "previous network prediction in Reinhard LDR",
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Teacher/Student history and synthetic-color diagnostics"
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--clip-length", type=int, default=None)
    parser.add_argument("--crop-size", type=int, default=None)
    parser.add_argument("--clip-index", type=int, default=0)
    parser.add_argument("--maximum-clips", type=int, default=1)
    parser.add_argument(
        "--history-modes", nargs="+", choices=HISTORY_MODES, default=HISTORY_MODES
    )
    parser.add_argument(
        "--synthetic-levels", nargs="+", type=float, default=(0.1, 0.25, 0.5, 0.75)
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if not arguments.checkpoint.is_file():
        raise FileNotFoundError(arguments.checkpoint)
    if not arguments.dataset_root.exists():
        raise FileNotFoundError(arguments.dataset_root)
    if arguments.maximum_clips <= 0:
        raise ValueError("maximum-clips must be positive")
    if arguments.clip_index < 0:
        raise ValueError("clip-index must be non-negative")
    if any(level < 0.0 or level >= 1.0 for level in arguments.synthetic_levels):
        raise ValueError("synthetic-levels must be in the Reinhard range [0,1)")

    device = _select_device(arguments.device)
    model, checkpoint = load_checkpoint_model(arguments.checkpoint.resolve(), device)
    clip_length = arguments.clip_length or int(
        _checkpoint_argument(checkpoint, "clip_length", 10)
    )
    crop_size = arguments.crop_size or int(
        _checkpoint_argument(checkpoint, "crop_size", 256)
    )
    seed = arguments.seed
    if seed is None:
        seed = int(_checkpoint_argument(checkpoint, "seed", 7)) + 1
    dataset = SsrSequenceDataset(
        arguments.dataset_root.resolve(),
        clip_length=clip_length,
        clip_stride=clip_length,
        crop_size=crop_size,
        apply_reinhard=bool(_checkpoint_argument(checkpoint, "apply_reinhard", True)),
        minimum_mask_fraction=float(
            _checkpoint_argument(checkpoint, "minimum_mask_fraction", 0.01)
        ),
        crop_sampling="mask",
        deployment_scale_probability=0.0,
        seed=seed,
        random_crop_each_access=False,
    )
    if arguments.clip_index >= len(dataset):
        raise ValueError(
            f"clip-index {arguments.clip_index} exceeds dataset size {len(dataset)}"
        )
    clip_indices = range(
        arguments.clip_index,
        min(arguments.clip_index + arguments.maximum_clips, len(dataset)),
    )
    reports = []
    with torch.inference_mode():
        for clip_index in clip_indices:
            sample = _move_sample(dataset[clip_index], device)
            donor_index = (clip_index + 1) % len(dataset)
            donor = _move_sample(dataset[donor_index], device)
            donor_predictions, _ = unroll_history_mode(model, donor, "recurrent")
            modes = {}
            for mode in arguments.history_modes:
                predictions, inputs = unroll_history_mode(
                    model,
                    sample,
                    mode,
                    foreign_predictions=(
                        donor_predictions if mode == "foreign_sequence" else None
                    ),
                )
                modes[mode] = summarize_history_mode(sample, predictions, inputs)
            reports.append(
                {
                    "clip_index": clip_index,
                    "sequence_directory": sample["sequence_directory"],
                    "start_frame": int(sample["start_frame"]),
                    "crop_origin": [int(value) for value in sample["crop_origin"]],
                    "foreign_sequence_directory": donor["sequence_directory"],
                    "input_contract": _input_contract_summary(sample),
                    "history_modes": modes,
                    "synthetic_color_probe": synthetic_color_probe(
                        model, sample, arguments.synthetic_levels
                    ),
                }
            )

    result = {
        "checkpoint": str(arguments.checkpoint.resolve()),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "model": checkpoint.get("model"),
        "base_channels": int(checkpoint["base_channels"]),
        "architecture": model.architecture,
        "normalization": model.normalization_name,
        "feature_channels": list(getattr(model, "feature_channels", ())),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "output_mode": str(_checkpoint_argument(checkpoint, "output_mode", "direct")),
        "device": str(device),
        "clips": reports,
    }
    output = arguments.output or (
        arguments.checkpoint.parent / "color_diagnostics" / "summary.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {output}")
    for report in reports:
        print(f"Clip {report['clip_index']}: {report['sequence_directory']}")
        for mode, values in report["history_modes"].items():
            aggregate = values["aggregate"]
            print(
                f"  {mode:16s} L1={aggregate['prediction_target_l1']:.6f}, "
                f"luma={aggregate['luminance_retention']:.3f}, "
                f"chroma={aggregate['chroma_retention']:.3f}, "
                f"hue={aggregate['prediction_target_hue_cosine']:.3f}"
            )


if __name__ == "__main__":
    main()
