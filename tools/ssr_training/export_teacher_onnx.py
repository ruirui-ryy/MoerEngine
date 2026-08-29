"""Export a trained neural SSR Teacher checkpoint for MoerEngine TensorRT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

try:
    from .export_student_onnx import export_deployment_onnx
except ImportError:
    from export_student_onnx import export_deployment_onnx  # type: ignore[no-redef]


def main() -> None:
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
    arguments = parser.parse_args()

    manifest_path = export_deployment_onnx(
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
    if manifest["model"] != "teacher":
        raise ValueError("export_teacher_onnx.py requires a Teacher checkpoint")
    validation = manifest["numerical_validation"]
    validation_text = "runtime validation skipped"
    if validation is not None:
        maximum = max(
            case["maximum_absolute_error"]
            for case in validation["cases"].values()
        )
        validation_text = f"maximum absolute error={maximum:.8g}"
    print(
        f"Exported {manifest['network']['parameter_count']:,}-parameter Teacher "
        f"to {manifest['onnx']['path']} ({validation_text})"
    )
    print(f"Wrote deployment manifest to {manifest_path}")


if __name__ == "__main__":
    main()
