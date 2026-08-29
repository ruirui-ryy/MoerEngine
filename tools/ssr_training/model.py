"""Baseline, teacher, and compact student U-Nets for neural SSR experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F


TEACHER_RADIANCE_HISTORY_CHANNELS = (0, 1, 2, 9, 10, 11, 12, 13, 14)
TEACHER_AUXILIARY_CHANNELS = (3, 4, 5, 6, 7, 8)
LEGACY_ARCHITECTURE = "legacy"
PAPER_ARCHITECTURE = "paper"
SUPPORTED_ARCHITECTURES = (LEGACY_ARCHITECTURE, PAPER_ARCHITECTURE)
SUPPORTED_NORMALIZATIONS = ("none", "groupnorm")


def checkpoint_architecture(checkpoint: Mapping[str, object]) -> str:
    """Read an architecture version, treating pre-versioning files as legacy."""

    arguments = checkpoint.get("arguments", {})
    argument_architecture = (
        arguments.get("architecture") if isinstance(arguments, Mapping) else None
    )
    architecture = str(
        checkpoint.get("architecture", argument_architecture or LEGACY_ARCHITECTURE)
    )
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Unsupported checkpoint architecture {architecture!r}")
    return architecture


def checkpoint_normalization(checkpoint: Mapping[str, object]) -> str:
    """Read normalization with explicit backward-compatible legacy fallback."""

    architecture = checkpoint_architecture(checkpoint)
    arguments = checkpoint.get("arguments", {})
    argument_normalization = (
        arguments.get("normalization") if isinstance(arguments, Mapping) else None
    )
    fallback = "groupnorm" if architecture == LEGACY_ARCHITECTURE else "none"
    normalization = str(
        checkpoint.get("normalization", argument_normalization or fallback)
    )
    if normalization not in SUPPORTED_NORMALIZATIONS:
        raise ValueError(f"Unsupported checkpoint normalization {normalization!r}")
    return normalization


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


class DilatedConvBlock(nn.Module):
    """Two convolutions with a dilated second layer for a wider field of view."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        *,
        dilation: int = 2,
    ) -> None:
        super().__init__()
        if dilation <= 0:
            raise ValueError("dilation must be positive")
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
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.GroupNorm(group_count, output_channels),
            nn.SiLU(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.layers(value)


class DilatedDownBlock(nn.Module):
    """Stride-2 downsampling followed by a dilated convolution block."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        *,
        dilation: int = 2,
    ) -> None:
        super().__init__()
        self.downsample = nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False,
        )
        self.block = DilatedConvBlock(
            output_channels,
            output_channels,
            dilation=dilation,
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(self.downsample(value))


class TeacherEncoder(nn.Module):
    """One independent stream of the teacher's dual-stream encoder."""

    def __init__(
        self,
        input_channels: int,
        feature_channels: Sequence[int],
        *,
        dilation: int,
    ) -> None:
        super().__init__()
        features = tuple(feature_channels)
        self.input_block = DilatedConvBlock(
            input_channels,
            features[0],
            dilation=dilation,
        )
        self.down_blocks = nn.ModuleList(
            DilatedDownBlock(
                input_count,
                output_count,
                dilation=dilation,
            )
            for input_count, output_count in zip(features[:-1], features[1:])
        )

    def forward(self, value: torch.Tensor) -> list[torch.Tensor]:
        features = [self.input_block(value)]
        for down_block in self.down_blocks:
            features.append(down_block(features[-1]))
        return features


class FeatureFusionBlock(nn.Module):
    """Fuse equal-resolution features from both teacher streams with 1x1 conv."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(),
        )

    def forward(
        self,
        radiance_history: torch.Tensor,
        auxiliary: torch.Tensor,
    ) -> torch.Tensor:
        if radiance_history.shape != auxiliary.shape:
            raise ValueError(
                "Teacher stream feature shapes do not match: "
                f"{tuple(radiance_history.shape)} and {tuple(auxiliary.shape)}"
            )
        return self.layers(torch.cat((radiance_history, auxiliary), dim=1))


class AtrousSpatialPyramidPooling(nn.Module):
    """Parallel multi-rate convolutions used at the teacher bottleneck."""

    def __init__(
        self,
        channels: int,
        *,
        dilation_rates: Sequence[int] = (1, 2, 4, 8),
    ) -> None:
        super().__init__()
        rates = tuple(int(rate) for rate in dilation_rates)
        if not rates or any(rate <= 0 for rate in rates):
            raise ValueError(f"ASPP dilation rates must be positive, got {rates}")
        self.dilation_rates = rates
        self.branches = nn.ModuleList(
            self._make_branch(channels, rate)
            for rate in rates
        )
        self.project = nn.Sequential(
            nn.Conv2d(
                channels * len(rates),
                channels,
                kernel_size=1,
                bias=False,
            ),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(),
        )

    @staticmethod
    def _make_branch(channels: int, dilation: int) -> nn.Sequential:
        kernel_size = 1 if dilation == 1 else 3
        padding = 0 if kernel_size == 1 else dilation
        return nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation if kernel_size == 3 else 1,
                bias=False,
            ),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.project(
            torch.cat([branch(value) for branch in self.branches], dim=1)
        )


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


class TeacherSsrUNet(nn.Module):
    """Five-level dual-stream teacher network from the neural SSR paper.

    Current noisy radiance and both recurrent RGB histories form the 9-channel
    radiance/history stream. The projected lobe, edge factor, and normalized
    hit distance form the independent 6-channel auxiliary stream. Equal-scale
    encoder features are fused by 1x1 convolutions before decoding.
    """

    def __init__(
        self,
        output_channels: int = 3,
        feature_channels: Sequence[int] = (64, 128, 256, 384, 512),
        *,
        encoder_dilation: int = 2,
        aspp_dilation_rates: Sequence[int] = (1, 2, 4, 8),
        output_mode: str = "direct",
    ) -> None:
        super().__init__()
        features = tuple(int(value) for value in feature_channels)
        if len(features) != 5:
            raise ValueError(
                "The paper teacher uses exactly five U-Net levels, got "
                f"{len(features)}"
            )
        if any(value <= 0 for value in features):
            raise ValueError(f"Feature channels must be positive, got {features}")
        if output_channels <= 0:
            raise ValueError("output_channels must be positive")
        if output_mode not in ("direct", "residual"):
            raise ValueError("output_mode must be 'direct' or 'residual'")

        self.input_channels = 15
        self.output_channels = int(output_channels)
        self.output_mode = output_mode
        self.feature_channels = features
        self.encoder_dilation = int(encoder_dilation)
        self.radiance_history_encoder = TeacherEncoder(
            len(TEACHER_RADIANCE_HISTORY_CHANNELS),
            features,
            dilation=self.encoder_dilation,
        )
        self.auxiliary_encoder = TeacherEncoder(
            len(TEACHER_AUXILIARY_CHANNELS),
            features,
            dilation=self.encoder_dilation,
        )
        self.fusion_blocks = nn.ModuleList(
            FeatureFusionBlock(channels)
            for channels in features
        )
        self.bottleneck = AtrousSpatialPyramidPooling(
            features[-1],
            dilation_rates=aspp_dilation_rates,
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
        if self.output_mode == "residual":
            nn.init.zeros_(self.output_head.weight)
            if self.output_head.bias is not None:
                nn.init.zeros_(self.output_head.bias)

    @staticmethod
    def split_inputs(
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if value.ndim != 4:
            raise ValueError(
                f"Expected input shape [N,C,H,W], received {tuple(value.shape)}"
            )
        if value.shape[1] != 15:
            raise ValueError(
                f"Expected 15 input channels, received {value.shape[1]}"
            )
        radiance_history = torch.cat(
            (value[:, 0:3], value[:, 9:15]),
            dim=1,
        )
        auxiliary = value[:, 3:9]
        return radiance_history, auxiliary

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

    def forward_with_features(
        self,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        radiance_history, auxiliary = self.split_inputs(value)
        radiance_features = self.radiance_history_encoder(radiance_history)
        auxiliary_features = self.auxiliary_encoder(auxiliary)
        fused_features = [
            fusion(radiance_feature, auxiliary_feature)
            for fusion, radiance_feature, auxiliary_feature in zip(
                self.fusion_blocks,
                radiance_features,
                auxiliary_features,
            )
        ]

        decoder_feature = self.bottleneck(fused_features[-1])
        for up_block, skip in zip(
            self.up_blocks,
            reversed(fused_features[:-1]),
        ):
            decoder_feature = up_block(decoder_feature, skip)
        output_logits = self.output_head(decoder_feature)
        if self.output_mode == "residual":
            output = torch.clamp(
                value[:, 0:3] + torch.tanh(output_logits),
                0.0,
                1.0,
            )
        else:
            output = torch.sigmoid(output_logits)
        return output, decoder_feature

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        output, _ = self.forward_with_features(value)
        return output

    @property
    def hidden_feature_channels(self) -> int:
        """Channels in Z_T, the final decoder feature used for distillation."""

        return self.feature_channels[0]

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class StudentSsrUNet(nn.Module):
    """Compact single-encoder student from the neural SSR paper."""

    def __init__(
        self,
        output_channels: int = 3,
        feature_channels: Sequence[int] = (16, 32, 64, 96, 128),
        *,
        encoder_dilation: int = 2,
        aspp_dilation_rates: Sequence[int] = (1, 2, 4, 8),
    ) -> None:
        super().__init__()
        features = tuple(int(value) for value in feature_channels)
        if len(features) != 5:
            raise ValueError(
                "The paper student uses exactly five U-Net levels, got "
                f"{len(features)}"
            )
        if any(value <= 0 for value in features):
            raise ValueError(f"Feature channels must be positive, got {features}")
        if output_channels <= 0:
            raise ValueError("output_channels must be positive")

        self.input_channels = 15
        self.output_channels = int(output_channels)
        self.output_mode = "direct"
        self.feature_channels = features
        self.encoder_dilation = int(encoder_dilation)
        self.encoder = TeacherEncoder(
            self.input_channels,
            features,
            dilation=self.encoder_dilation,
        )
        self.bottleneck = AtrousSpatialPyramidPooling(
            features[-1],
            dilation_rates=aspp_dilation_rates,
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

    def forward_with_features(
        self,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if value.ndim != 4:
            raise ValueError(
                f"Expected input shape [N,C,H,W], received {tuple(value.shape)}"
            )
        if value.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} input channels, "
                f"received {value.shape[1]}"
            )
        encoder_features = self.encoder(value)
        decoder_feature = self.bottleneck(encoder_features[-1])
        for up_block, skip in zip(
            self.up_blocks,
            reversed(encoder_features[:-1]),
        ):
            decoder_feature = up_block(decoder_feature, skip)
        output = torch.sigmoid(self.output_head(decoder_feature))
        return output, decoder_feature

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        output, _ = self.forward_with_features(value)
        return output

    @property
    def hidden_feature_channels(self) -> int:
        return self.feature_channels[0]

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class StudentFeatureAlignment(nn.Module):
    """Learnable per-pixel linear map T_align from Z_S to Z_T."""

    def __init__(self, student_channels: int, teacher_channels: int) -> None:
        super().__init__()
        if student_channels <= 0 or teacher_channels <= 0:
            raise ValueError("Feature alignment channels must be positive")
        self.student_channels = int(student_channels)
        self.teacher_channels = int(teacher_channels)
        self.projection = nn.Conv2d(
            self.student_channels,
            self.teacher_channels,
            kernel_size=1,
            bias=True,
        )
        nn.init.kaiming_normal_(
            self.projection.weight,
            mode="fan_out",
            nonlinearity="linear",
        )
        nn.init.zeros_(self.projection.bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 4 or value.shape[1] != self.student_channels:
            raise ValueError(
                "Student feature alignment expected [N,"
                f"{self.student_channels},H,W], got {tuple(value.shape)}"
            )
        return self.projection(value)


def _paper_normalization(name: str, channels: int) -> nn.Module:
    if name == "none":
        return nn.Identity()
    if name == "groupnorm":
        return nn.GroupNorm(_group_count(channels), channels)
    raise ValueError(
        f"Unsupported normalization {name!r}; expected one of "
        f"{SUPPORTED_NORMALIZATIONS}"
    )


class PaperSeparableConvBlock(nn.Module):
    """Paper 3x3 depthwise convolution followed by 1x1 pointwise convolution."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        *,
        dilation: int = 1,
        normalization: str = "none",
    ) -> None:
        super().__init__()
        if input_channels <= 0 or output_channels <= 0:
            raise ValueError("Paper convolution channels must be positive")
        if dilation <= 0:
            raise ValueError("Paper convolution dilation must be positive")
        use_bias = normalization == "none"
        self.depthwise = nn.Conv2d(
            input_channels,
            input_channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            groups=input_channels,
            bias=use_bias,
        )
        self.depthwise_normalization = _paper_normalization(
            normalization, input_channels
        )
        self.pointwise = nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=1,
            bias=use_bias,
        )
        self.pointwise_normalization = _paper_normalization(
            normalization, output_channels
        )
        self.activation = nn.ReLU(inplace=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.activation(
            self.depthwise_normalization(self.depthwise(value))
        )
        return self.activation(
            self.pointwise_normalization(self.pointwise(value))
        )


class PaperEncoder(nn.Module):
    """Five encoder levels separated by parameter-free average pooling."""

    def __init__(
        self,
        input_channels: int,
        feature_channels: Sequence[int],
        *,
        dilation: int,
        normalization: str,
    ) -> None:
        super().__init__()
        features = tuple(int(value) for value in feature_channels)
        self.blocks = nn.ModuleList(
            PaperSeparableConvBlock(
                input_channels if index == 0 else features[index - 1],
                output_channels,
                dilation=dilation,
                normalization=normalization,
            )
            for index, output_channels in enumerate(features)
        )
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2, ceil_mode=True)

    def forward(self, value: torch.Tensor) -> list[torch.Tensor]:
        features: list[torch.Tensor] = []
        for index, block in enumerate(self.blocks):
            if index > 0:
                value = self.pool(value)
            value = block(value)
            features.append(value)
        return features


class PaperFeatureFusionBlock(nn.Module):
    """Teacher 1x1 fusion of the two equal-scale encoder streams."""

    def __init__(self, channels: int, *, normalization: str) -> None:
        super().__init__()
        use_bias = normalization == "none"
        self.projection = nn.Conv2d(
            channels * 2, channels, kernel_size=1, bias=use_bias
        )
        self.normalization = _paper_normalization(normalization, channels)
        self.activation = nn.ReLU(inplace=False)

    def forward(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        if first.shape != second.shape:
            raise ValueError(
                "Paper Teacher stream feature shapes differ: "
                f"{tuple(first.shape)} and {tuple(second.shape)}"
            )
        return self.activation(
            self.normalization(self.projection(torch.cat((first, second), dim=1)))
        )


class PaperAspp(nn.Module):
    """Depthwise-separable ASPP for the paper-aligned bottleneck.

    ASPP rates are not published. Rates 1, 2, and 4 are recorded engineering
    choices and place the sigma=2 Student close to the reported 0.12M params.
    """

    def __init__(
        self,
        channels: int,
        *,
        dilation_rates: Sequence[int] = (1, 2, 4),
        normalization: str = "none",
    ) -> None:
        super().__init__()
        rates = tuple(int(value) for value in dilation_rates)
        if not rates or any(value <= 0 for value in rates):
            raise ValueError(f"Invalid paper ASPP dilation rates {rates}")
        self.dilation_rates = rates
        self.branches = nn.ModuleList(
            PaperSeparableConvBlock(
                channels,
                channels,
                dilation=rate,
                normalization=normalization,
            )
            for rate in rates
        )
        use_bias = normalization == "none"
        self.project = nn.Conv2d(
            channels * len(rates), channels, kernel_size=1, bias=use_bias
        )
        self.normalization = _paper_normalization(normalization, channels)
        self.activation = nn.ReLU(inplace=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = torch.cat([branch(value) for branch in self.branches], dim=1)
        return self.activation(self.normalization(self.project(value)))


class PaperAdditiveUpBlock(nn.Module):
    """Bilinear upsampling, separable refinement, and additive skip."""

    def __init__(
        self,
        input_channels: int,
        skip_channels: int,
        *,
        normalization: str,
    ) -> None:
        super().__init__()
        self.block = PaperSeparableConvBlock(
            input_channels,
            skip_channels,
            normalization=normalization,
        )
        self.activation = nn.ReLU(inplace=False)

    def forward(self, value: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        value = F.interpolate(
            value,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        value = self.block(value)
        if value.shape != skip.shape:
            raise ValueError(
                f"Paper additive skip shapes differ: {tuple(value.shape)} and "
                f"{tuple(skip.shape)}"
            )
        return self.activation(value + skip)


class _PaperSsrUNetBase(nn.Module):
    input_channels = 15
    output_channels = 3
    architecture = PAPER_ARCHITECTURE
    activation_name = "relu"

    def _initialize_paper_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _validate_input(self, value: torch.Tensor) -> None:
        if value.ndim != 4 or value.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected [N,{self.input_channels},H,W], got {tuple(value.shape)}"
            )

    @property
    def hidden_feature_channels(self) -> int:
        return self.feature_channels[0]

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class PaperTeacherSsrUNet(_PaperSsrUNetBase):
    """Paper-aligned dual-stream Teacher with sigma=16 channel scaling."""

    def __init__(
        self,
        feature_channels: Sequence[int] = (64, 128, 256, 512, 1024),
        *,
        encoder_dilation: int = 2,
        aspp_dilation_rates: Sequence[int] = (1, 2, 4),
        normalization: str = "none",
        output_mode: str = "direct",
    ) -> None:
        super().__init__()
        features = tuple(int(value) for value in feature_channels)
        if len(features) != 5:
            raise ValueError("Paper Teacher requires exactly five levels")
        if output_mode != "direct":
            raise ValueError("Paper Teacher currently supports direct output only")
        self.feature_channels = features
        self.normalization_name = normalization
        self.encoder_dilation = int(encoder_dilation)
        self.output_mode = output_mode
        self.radiance_history_encoder = PaperEncoder(
            len(TEACHER_RADIANCE_HISTORY_CHANNELS),
            features,
            dilation=self.encoder_dilation,
            normalization=normalization,
        )
        self.auxiliary_encoder = PaperEncoder(
            len(TEACHER_AUXILIARY_CHANNELS),
            features,
            dilation=self.encoder_dilation,
            normalization=normalization,
        )
        self.fusion_blocks = nn.ModuleList(
            PaperFeatureFusionBlock(channels, normalization=normalization)
            for channels in features
        )
        self.bottleneck = PaperAspp(
            features[-1],
            dilation_rates=aspp_dilation_rates,
            normalization=normalization,
        )
        self.up_blocks = nn.ModuleList(
            PaperAdditiveUpBlock(input_count, skip_count, normalization=normalization)
            for input_count, skip_count in zip(
                reversed(features[1:]), reversed(features[:-1])
            )
        )
        self.output_head = nn.Conv2d(features[0], 3, kernel_size=1)
        self._initialize_paper_parameters()

    @staticmethod
    def split_inputs(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.cat((value[:, 0:3], value[:, 9:15]), dim=1), value[:, 3:9]

    def forward_with_features(
        self, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_input(value)
        radiance, auxiliary = self.split_inputs(value)
        radiance_features = self.radiance_history_encoder(radiance)
        auxiliary_features = self.auxiliary_encoder(auxiliary)
        fused = [
            block(first, second)
            for block, first, second in zip(
                self.fusion_blocks, radiance_features, auxiliary_features
            )
        ]
        decoder_feature = self.bottleneck(fused[-1])
        for block, skip in zip(self.up_blocks, reversed(fused[:-1])):
            decoder_feature = block(decoder_feature, skip)
        return torch.sigmoid(self.output_head(decoder_feature)), decoder_feature

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.forward_with_features(value)[0]


class PaperStudentSsrUNet(_PaperSsrUNetBase):
    """Paper-aligned single-stream Student with sigma=2 channel scaling."""

    output_mode = "direct"

    def __init__(
        self,
        feature_channels: Sequence[int] = (8, 16, 32, 64, 128),
        *,
        encoder_dilation: int = 2,
        aspp_dilation_rates: Sequence[int] = (1, 2, 4),
        normalization: str = "none",
    ) -> None:
        super().__init__()
        features = tuple(int(value) for value in feature_channels)
        if len(features) != 5:
            raise ValueError("Paper Student requires exactly five levels")
        self.feature_channels = features
        self.normalization_name = normalization
        self.encoder_dilation = int(encoder_dilation)
        self.encoder = PaperEncoder(
            self.input_channels,
            features,
            dilation=self.encoder_dilation,
            normalization=normalization,
        )
        self.bottleneck = PaperAspp(
            features[-1],
            dilation_rates=aspp_dilation_rates,
            normalization=normalization,
        )
        self.up_blocks = nn.ModuleList(
            PaperAdditiveUpBlock(input_count, skip_count, normalization=normalization)
            for input_count, skip_count in zip(
                reversed(features[1:]), reversed(features[:-1])
            )
        )
        self.output_head = nn.Conv2d(features[0], 3, kernel_size=1)
        self._initialize_paper_parameters()

    def forward_with_features(
        self, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_input(value)
        features = self.encoder(value)
        decoder_feature = self.bottleneck(features[-1])
        for block, skip in zip(self.up_blocks, reversed(features[:-1])):
            decoder_feature = block(decoder_feature, skip)
        return torch.sigmoid(self.output_head(decoder_feature)), decoder_feature

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.forward_with_features(value)[0]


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


def create_teacher_unet(
    base_channels: int = 64,
    *,
    architecture: str = LEGACY_ARCHITECTURE,
    normalization: str | None = None,
    output_mode: str = "direct",
) -> TeacherSsrUNet | PaperTeacherSsrUNet:
    """Construct a versioned five-level dual-stream Teacher."""

    if base_channels <= 0:
        raise ValueError("base_channels must be positive")
    if architecture == LEGACY_ARCHITECTURE:
        if normalization not in (None, "groupnorm"):
            raise ValueError("Legacy Teacher normalization is fixed to groupnorm")
        features = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 6,
            base_channels * 8,
        )
        model = TeacherSsrUNet(feature_channels=features, output_mode=output_mode)
        model.architecture = LEGACY_ARCHITECTURE
        model.normalization_name = "groupnorm"
        model.activation_name = "silu"
        return model
    if architecture == PAPER_ARCHITECTURE:
        features = tuple(base_channels * (2**index) for index in range(5))
        return PaperTeacherSsrUNet(
            feature_channels=features,
            normalization=normalization or "none",
            output_mode=output_mode,
        )
    raise ValueError(
        f"Unsupported Teacher architecture {architecture!r}; expected one of "
        f"{SUPPORTED_ARCHITECTURES}"
    )


def create_student_unet(
    base_channels: int = 16,
    *,
    architecture: str = LEGACY_ARCHITECTURE,
    normalization: str | None = None,
) -> StudentSsrUNet | PaperStudentSsrUNet:
    """Construct a versioned five-level shared-encoder Student."""

    if base_channels <= 0:
        raise ValueError("base_channels must be positive")
    if architecture == LEGACY_ARCHITECTURE:
        if normalization not in (None, "groupnorm"):
            raise ValueError("Legacy Student normalization is fixed to groupnorm")
        features = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 6,
            base_channels * 8,
        )
        model = StudentSsrUNet(feature_channels=features)
        model.architecture = LEGACY_ARCHITECTURE
        model.normalization_name = "groupnorm"
        model.activation_name = "silu"
        return model
    if architecture == PAPER_ARCHITECTURE:
        features = tuple(base_channels * (2**index) for index in range(5))
        return PaperStudentSsrUNet(
            feature_channels=features,
            normalization=normalization or "none",
        )
    raise ValueError(
        f"Unsupported Student architecture {architecture!r}; expected one of "
        f"{SUPPORTED_ARCHITECTURES}"
    )
