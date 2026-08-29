"""Export a trained neural SSR Student checkpoint to a deployment ONNX."""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

try:
    from .dataset import INPUT_CHANNEL_NAMES
    from .model import (
        checkpoint_architecture,
        checkpoint_normalization,
        create_teacher_unet,
        create_student_unet,
    )
except ImportError:
    from dataset import INPUT_CHANNEL_NAMES  # type: ignore[no-redef]
    from model import (  # type: ignore[no-redef]
        checkpoint_architecture,
        checkpoint_normalization,
        create_teacher_unet,
        create_student_unet,
    )


EXPORT_CONTRACT = "moer_neural_ssr_student_onnx_v1"
INPUT_NAME = "ssr_features"
OUTPUT_NAME = "ssr_prediction"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_student_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("model") != "student":
        raise ValueError(f"Checkpoint is not a Student: {checkpoint_path}")
    if tuple(checkpoint.get("input_channel_names", ())) != INPUT_CHANNEL_NAMES:
        raise ValueError("Checkpoint input channels do not match the deployment contract")
    output_mode = str(checkpoint.get("arguments", {}).get("output_mode", "direct"))
    if output_mode != "direct":
        raise ValueError(
            f"Student deployment currently requires direct output mode, got {output_mode!r}"
        )
    base_channels = int(checkpoint["base_channels"])
    model = create_student_unet(
        base_channels,
        architecture=checkpoint_architecture(checkpoint),
        normalization=checkpoint_normalization(checkpoint),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval().requires_grad_(False).to(device)
    return model, checkpoint


def _load_deployment_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_kind = str(checkpoint.get("model", ""))
    if model_kind not in ("student", "teacher"):
        raise ValueError(f"Checkpoint is not a Student or Teacher: {checkpoint_path}")
    if tuple(checkpoint.get("input_channel_names", ())) != INPUT_CHANNEL_NAMES:
        raise ValueError("Checkpoint input channels do not match the deployment contract")
    output_mode = str(checkpoint.get("arguments", {}).get("output_mode", "direct"))
    if output_mode != "direct":
        raise ValueError(
            f"Neural SSR deployment requires direct output mode, got {output_mode!r}"
        )
    base_channels = int(checkpoint["base_channels"])
    factory = create_student_unet if model_kind == "student" else create_teacher_unet
    model = factory(
        base_channels,
        architecture=checkpoint_architecture(checkpoint),
        normalization=checkpoint_normalization(checkpoint),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval().requires_grad_(False).to(device)
    return model, checkpoint


def _make_validation_input(
    height: int,
    width: int,
    *,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    value = torch.rand((1, len(INPUT_CHANNEL_NAMES), height, width), generator=generator)
    # Projected radii and edge factor are clamped to [0,2] by Ssr.hlsl.
    # Projected major direction uses signed XY; hit distance and all
    # Reinhard radiance/history channels use [0,1].
    value[:, 3:5] *= 2.0
    value[:, 5:7] = value[:, 5:7] * 2.0 - 1.0
    value[:, 7:8] *= 2.0
    return value.to(device)


def _require_onnx() -> Any:
    try:
        import onnx
    except ImportError as error:
        raise RuntimeError(
            "ONNX export requires the 'onnx' package. Install onnx and "
            "onnxruntime in the active training environment."
        ) from error
    return onnx


def _validate_with_onnxruntime(
    onnx_path: Path,
    model: nn.Module,
    height: int,
    width: int,
    *,
    seed: int,
    device: torch.device,
    absolute_tolerance: float,
) -> dict[str, Any]:
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError(
            "Numerical ONNX validation requires the 'onnxruntime' package."
        ) from error

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    cases = {
        "zero": torch.zeros(
            (1, len(INPUT_CHANNEL_NAMES), height, width),
            dtype=torch.float32,
            device=device,
        ),
        "representative_random": _make_validation_input(
            height, width, seed=seed, device=device
        ),
    }
    results: dict[str, dict[str, float]] = {}
    failed_cases: list[str] = []
    with torch.inference_mode():
        for name, value in cases.items():
            reference = model(value).float().cpu().numpy()
            actual = session.run(
                [OUTPUT_NAME],
                {INPUT_NAME: value.float().cpu().numpy()},
            )[0]
            difference = np.abs(reference - actual)
            maximum = float(difference.max())
            mean = float(difference.mean())
            results[name] = {
                "maximum_absolute_error": maximum,
                "mean_absolute_error": mean,
            }
            if not np.isfinite(actual).all():
                raise RuntimeError(f"ONNX Runtime produced non-finite values for {name}")
            if maximum > absolute_tolerance:
                failed_cases.append(
                    f"{name}: max={maximum:.8g}, mean={mean:.8g}"
                )
    if failed_cases:
        raise RuntimeError(
            "ONNX parity failed (max tolerance "
            f"{absolute_tolerance:.8g}): " + "; ".join(failed_cases)
        )
    return {
        "backend": "onnxruntime",
        "providers": session.get_providers(),
        "absolute_tolerance": absolute_tolerance,
        "cases": results,
    }


def _build_manifest(
    checkpoint_path: Path,
    onnx_path: Path,
    checkpoint: dict[str, Any],
    model: nn.Module,
    height: int,
    width: int,
    opset: int,
    validation: dict[str, Any] | None,
) -> dict[str, Any]:
    model_kind = str(checkpoint.get("model", "student"))
    return {
        "contract": f"moer_neural_ssr_{model_kind}_onnx_v1",
        "model": model_kind,
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": _sha256(checkpoint_path),
            "epoch": int(checkpoint.get("epoch", -1)),
            "global_step": int(checkpoint.get("global_step", -1)),
            "best_validation_loss": float(
                checkpoint.get("best_validation_loss", float("nan"))
            ),
        },
        "network": {
            "architecture": model.architecture,
            "normalization": model.normalization_name,
            "activation": model.activation_name,
            "base_channels": int(checkpoint["base_channels"]),
            "feature_channels": list(model.feature_channels),
            "parameter_count": model.parameter_count,
            "output_mode": "direct",
            "distillation_alignment_included": False,
        },
        "onnx": {
            "path": str(onnx_path),
            "sha256": _sha256(onnx_path),
            "opset": opset,
            "torch_version": torch.__version__,
            "fixed_spatial_shape": True,
        },
        "input": {
            "name": INPUT_NAME,
            "dtype": "float32",
            "layout": "NCHW",
            "shape": [1, len(INPUT_CHANNEL_NAMES), height, width],
            "channel_names": list(INPUT_CHANNEL_NAMES),
            "radiance_encoding": "reinhard_ldr_x_over_one_plus_x",
            "lobe_radius_range": [0.0, 2.0],
            "lobe_direction_range": [-1.0, 1.0],
            "edge_factor_range": [0.0, 2.0],
            "normalized_hit_distance_range": [0.0, 1.0],
            "history_contract": (
                "glossy and geometry histories are externally warped previous "
                f"{model_kind.title()} predictions in Reinhard LDR"
            ),
        },
        "output": {
            "name": OUTPUT_NAME,
            "dtype": "float32",
            "layout": "NCHW",
            "shape": [1, 3, height, width],
            "encoding": "reinhard_ldr",
            "range": [0.0, 1.0],
            "hdr_decode": "ldr / max(1 - ldr, epsilon)",
        },
        "numerical_validation": validation,
    }


def export_student_onnx(
    checkpoint_path: Path,
    output_path: Path,
    *,
    height: int,
    width: int,
    opset: int = 17,
    device: torch.device = torch.device("cpu"),
    seed: int = 17,
    validate_runtime: bool = True,
    absolute_tolerance: float = 5e-4,
) -> Path:
    if height <= 0 or width <= 0:
        raise ValueError("Export height and width must be positive")
    if opset < 17:
        raise ValueError("The deployment exporter requires ONNX opset 17 or newer")
    onnx = _require_onnx()
    checkpoint_path = checkpoint_path.resolve()
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".exporting")
    temporary_path.unlink(missing_ok=True)
    model, checkpoint = _load_student_checkpoint(checkpoint_path, device)
    example = _make_validation_input(height, width, seed=seed, device=device)

    try:
        # The graph is intentionally static, so Python checks of the fixed
        # channel and GroupNorm shapes are constants rather than accidental
        # dynamic axes. Export and validate a side file so a failed parity
        # check cannot overwrite the last known-good deployment model.
        with torch.inference_mode(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
            warnings.filterwarnings(
                "ignore",
                category=DeprecationWarning,
                module=r"torch\.onnx\..*",
            )
            torch.onnx.export(
                model,
                (example,),
                temporary_path,
                input_names=[INPUT_NAME],
                output_names=[OUTPUT_NAME],
                opset_version=opset,
                export_params=True,
                do_constant_folding=True,
                dynamo=False,
            )
        exported = onnx.load(str(temporary_path))
        onnx.helper.set_model_props(
            exported,
            {
                "moer_contract": EXPORT_CONTRACT,
                "moer_input_channels": json.dumps(list(INPUT_CHANNEL_NAMES)),
                "moer_input_encoding": "reinhard_ldr_and_renderer_auxiliary_ranges",
                "moer_output_encoding": "reinhard_ldr",
                "moer_fixed_shape": json.dumps([1, 15, height, width]),
            },
        )
        onnx.save(exported, str(temporary_path))
        onnx.checker.check_model(exported)

        validation = None
        if validate_runtime:
            validation = _validate_with_onnxruntime(
                temporary_path,
                model,
                height,
                width,
                seed=seed + 1,
                device=device,
                absolute_tolerance=absolute_tolerance,
            )
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    manifest = _build_manifest(
        checkpoint_path,
        output_path,
        checkpoint,
        model,
        height,
        width,
        opset,
        validation,
    )
    manifest_path = output_path.with_suffix(output_path.suffix + ".json")
    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest_path


def export_deployment_onnx(
    checkpoint_path: Path,
    output_path: Path,
    *,
    height: int,
    width: int,
    opset: int = 17,
    device: torch.device = torch.device("cpu"),
    seed: int = 17,
    validate_runtime: bool = True,
    absolute_tolerance: float = 5e-4,
) -> Path:
    """Export either a Teacher or Student with the shared runtime contract."""
    if height <= 0 or width <= 0:
        raise ValueError("Export height and width must be positive")
    if opset < 17:
        raise ValueError("The deployment exporter requires ONNX opset 17 or newer")
    onnx = _require_onnx()
    checkpoint_path = checkpoint_path.resolve()
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".exporting")
    temporary_path.unlink(missing_ok=True)
    model, checkpoint = _load_deployment_checkpoint(checkpoint_path, device)
    example = _make_validation_input(height, width, seed=seed, device=device)

    try:
        with torch.inference_mode(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
            warnings.filterwarnings(
                "ignore", category=DeprecationWarning, module=r"torch\.onnx\..*"
            )
            torch.onnx.export(
                model,
                (example,),
                temporary_path,
                input_names=[INPUT_NAME],
                output_names=[OUTPUT_NAME],
                opset_version=opset,
                export_params=True,
                do_constant_folding=True,
                dynamo=False,
            )
        exported = onnx.load(str(temporary_path))
        model_kind = str(checkpoint["model"])
        onnx.helper.set_model_props(
            exported,
            {
                "moer_contract": f"moer_neural_ssr_{model_kind}_onnx_v1",
                "moer_model": model_kind,
                "moer_input_channels": json.dumps(list(INPUT_CHANNEL_NAMES)),
                "moer_input_encoding": "reinhard_ldr_and_renderer_auxiliary_ranges",
                "moer_output_encoding": "reinhard_ldr",
                "moer_fixed_shape": json.dumps([1, 15, height, width]),
            },
        )
        onnx.save(exported, str(temporary_path))
        onnx.checker.check_model(exported)
        validation = None
        if validate_runtime:
            validation = _validate_with_onnxruntime(
                temporary_path,
                model,
                height,
                width,
                seed=seed + 1,
                device=device,
                absolute_tolerance=absolute_tolerance,
            )
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    manifest = _build_manifest(
        checkpoint_path,
        output_path,
        checkpoint,
        model,
        height,
        width,
        opset,
        validation,
    )
    manifest_path = output_path.with_suffix(output_path.suffix + ".json")
    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest_path


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--absolute-tolerance", type=float, default=5e-4)
    parser.add_argument("--skip-runtime-validation", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    manifest_path = export_student_onnx(
        arguments.checkpoint,
        arguments.output,
        height=arguments.height,
        width=arguments.width,
        opset=arguments.opset,
        device=torch.device(arguments.device),
        seed=arguments.seed,
        validate_runtime=not arguments.skip_runtime_validation,
        absolute_tolerance=arguments.absolute_tolerance,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validation = manifest["numerical_validation"]
    if validation is None:
        validation_text = "runtime validation skipped"
    else:
        maximum = max(
            case["maximum_absolute_error"]
            for case in validation["cases"].values()
        )
        validation_text = f"maximum absolute error={maximum:.8g}"
    print(
        f"Exported {manifest['network']['parameter_count']:,}-parameter Student "
        f"to {manifest['onnx']['path']} ({validation_text})"
    )
    print(f"Wrote deployment manifest to {manifest_path}")


if __name__ == "__main__":
    main()
