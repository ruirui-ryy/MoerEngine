"""Baseline U-Net for MoerEngine neural SSR experiments.

This is deliberately a simple shared-encoder model used to verify the data and
training pipeline. It is not yet the paper's dual-stream teacher network or its
compressed student network.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


def _group_count(channel_count: int, maximum_groups: int = 8) -> int:
    """Choose the largest GroupNorm group count that divides the channels."""

    for group_count in range(min(maximum_groups, channel_count), 0, -1):
        if channel_count % group_count == 0:
            return group_count
    return 1


class ConvBlock(nn.Module):
    """Two 3x3 convolutions with GroupNorm and SiLU."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        group_count = _group_count(output_channels)
        self.layers = nn.Sequential(
            nn.Conv2d(
                input_channels,
                output_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(group_count, output_channels),
            nn.SiLU(),
            nn.Conv2d(
                output_channels,
                output_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(group_count, output_channels),
            nn.SiLU(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.layers(value)


class DownBlock(nn.Module):
    """Stride-2 downsampling followed by a convolution block."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.downsample = nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False,
        )
        self.block = ConvBlock(output_channels, output_channels)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(self.downsample(value))


class UpBlock(nn.Module):
    """Bilinear upsampling, skip concatenation, and feature refinement."""

    def __init__(self, input_channels: int, skip_channels: int) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(input_channels, skip_channels, kernel_size=1)
        self.block = ConvBlock(skip_channels * 2, skip_channels)

    def forward(
        self,
        value: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        value = F.interpolate(
            value,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        value = self.reduce(value)
        return self.block(torch.cat((value, skip), dim=1))


class SsrUNet(nn.Module):
    """Five-level baseline U-Net mapping 15 SSR features to LDR RGB."""

    def __init__(
        self,
        input_channels: int = 15,
        output_channels: int = 3,
        feature_channels: Sequence[int] = (16, 32, 64, 96, 128),
    ) -> None:
        super().__init__()
        features = tuple(int(value) for value in feature_channels)
        if len(features) < 2:
            raise ValueError("U-Net requires at least two feature levels")
        if any(value <= 0 for value in features):
            raise ValueError(f"Feature channels must be positive, got {features}")

        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        self.feature_channels = features

        self.input_block = ConvBlock(self.input_channels, features[0])
        self.down_blocks = nn.ModuleList(
            DownBlock(input_count, output_count)
            for input_count, output_count in zip(features[:-1], features[1:])
        )
        self.up_blocks = nn.ModuleList(
            UpBlock(input_count, skip_count)
            for input_count, skip_count in zip(
                reversed(features[1:]),
                reversed(features[:-1]),
            )
        )
        self.output_head = nn.Conv2d(
            features[0],
            self.output_channels,
            kernel_size=1,
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 4:
            raise ValueError(
                f"Expected input shape [N,C,H,W], received {tuple(value.shape)}"
            )
        if value.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} input channels, "
                f"received {value.shape[1]}"
            )

        skips: list[torch.Tensor] = []
        value = self.input_block(value)
        for down_block in self.down_blocks:
            skips.append(value)
            value = down_block(value)
        for up_block, skip in zip(self.up_blocks, reversed(skips)):
            value = up_block(value, skip)

        # Dataset targets use Reinhard LDR in [0,1), so sigmoid gives the
        # baseline an explicit, stable output range.
        return torch.sigmoid(self.output_head(value))

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def create_baseline_unet(base_channels: int = 16) -> SsrUNet:
    """Construct the default five-level model with a scalable width."""

    if base_channels <= 0:
        raise ValueError("base_channels must be positive")
    features = (
        base_channels,
        base_channels * 2,
        base_channels * 4,
        base_channels * 6,
        base_channels * 8,
    )
    return SsrUNet(feature_channels=features)
