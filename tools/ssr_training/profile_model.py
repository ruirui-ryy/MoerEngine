"""Profile versioned neural SSR model parameters and convolution MACs."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn

try:
    from .model import (
        SUPPORTED_ARCHITECTURES,
        SUPPORTED_NORMALIZATIONS,
        create_student_unet,
        create_teacher_unet,
    )
except ImportError:
    from model import (  # type: ignore[no-redef]
        SUPPORTED_ARCHITECTURES,
        SUPPORTED_NORMALIZATIONS,
        create_student_unet,
        create_teacher_unet,
    )


def convolution_macs(
    model: nn.Module,
    input_shape: tuple[int, int, int, int],
) -> int:
    """Count Conv2d multiply-accumulates with metadata-only tensors."""

    profiled = copy.deepcopy(model).to("meta").eval()
    total = 0

    def count(module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal total
        assert isinstance(module, nn.Conv2d)
        kernel_height, kernel_width = module.kernel_size
        operations_per_output = (
            module.in_channels // module.groups * kernel_height * kernel_width
        )
        total += int(output.numel()) * operations_per_output

    handles = [
        module.register_forward_hook(count)
        for module in profiled.modules()
        if isinstance(module, nn.Conv2d)
    ]
    try:
        with torch.inference_mode():
            profiled(torch.empty(input_shape, device="meta"))
    finally:
        for handle in handles:
            handle.remove()
    return total


def model_profile(
    model: nn.Module,
    *,
    height: int,
    width: int,
) -> dict[str, object]:
    macs = convolution_macs(model, (1, 15, height, width))
    return {
        "architecture": model.architecture,
        "normalization": model.normalization_name,
        "activation": model.activation_name,
        "feature_channels": list(model.feature_channels),
        "parameter_count": model.parameter_count,
        "input_shape": [1, 15, height, width],
        "conv_macs": macs,
        "conv_macs_g": macs / 1e9,
        "conv_flops_2_per_mac_g": macs * 2.0 / 1e9,
        "counting_scope": "Conv2d only; THOP-compatible MAC convention",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile neural SSR architectures")
    parser.add_argument("--architecture", choices=SUPPORTED_ARCHITECTURES, default="paper")
    parser.add_argument("--normalization", choices=SUPPORTED_NORMALIZATIONS, default="none")
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args()
    teacher_base = 64 if arguments.architecture == "paper" else 32
    student_base = 8 if arguments.architecture == "paper" else 16
    result = {
        "teacher": model_profile(
            create_teacher_unet(
                teacher_base,
                architecture=arguments.architecture,
                normalization=arguments.normalization,
            ),
            height=arguments.height,
            width=arguments.width,
        ),
        "student": model_profile(
            create_student_unet(
                student_base,
                architecture=arguments.architecture,
                normalization=arguments.normalization,
            ),
            height=arguments.height,
            width=arguments.width,
        ),
    }
    encoded = json.dumps(result, indent=2)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(encoded, encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
