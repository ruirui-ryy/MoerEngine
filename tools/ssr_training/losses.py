"""Loss functions for neural SSR training."""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


VGG19_WEIGHTS_URL = "https://download.pytorch.org/models/vgg19-dcbb9e9d.pth"
VGG19_WEIGHTS_FILENAME = "vgg19-dcbb9e9d.pth"
VGG19_WEIGHTS_HASH_PREFIX = "dcbb9e9d"
VGG19_FEATURE_LAYERS = (3, 8, 17, 26)
VGG19_FEATURE_NAMES = ("relu1_2", "relu2_2", "relu3_4", "relu4_4")
MS_SSIM_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def default_vgg19_download_directory() -> Path:
    """Return PyTorch's persistent checkpoint cache directory."""

    return Path(torch.hub.get_dir()) / "checkpoints"


def _checkpoint_has_expected_hash(path: Path) -> bool:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().startswith(VGG19_WEIGHTS_HASH_PREFIX)


def _load_official_vgg19_weights(
    download_directory: str | Path | None,
) -> dict[str, torch.Tensor]:
    directory = (
        Path(download_directory)
        if download_directory is not None
        else default_vgg19_download_directory()
    )
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = directory / VGG19_WEIGHTS_FILENAME

    if checkpoint_path.exists() and not _checkpoint_has_expected_hash(checkpoint_path):
        warnings.warn(
            f"Removing corrupt VGG19 checkpoint {checkpoint_path}",
            RuntimeWarning,
            stacklevel=2,
        )
        checkpoint_path.unlink()

    # A proxy or interrupted connection can occasionally return a truncated file.
    # PyTorch removes its temporary download after a hash failure; retry once so a
    # transient failure does not abort an otherwise long training command.
    for attempt in range(2):
        try:
            state_dict = torch.hub.load_state_dict_from_url(
                VGG19_WEIGHTS_URL,
                model_dir=str(directory),
                map_location="cpu",
                progress=True,
                check_hash=True,
                file_name=VGG19_WEIGHTS_FILENAME,
            )
            if not _checkpoint_has_expected_hash(checkpoint_path):
                raise RuntimeError(
                    "Downloaded VGG19 checkpoint failed SHA-256 validation: "
                    f"{checkpoint_path}"
                )
            return state_dict
        except (OSError, RuntimeError) as error:
            if checkpoint_path.exists():
                checkpoint_path.unlink()
            if attempt == 1:
                raise RuntimeError(
                    "Unable to download a valid VGG19 checkpoint after two "
                    f"attempts. Cache directory: {directory}"
                ) from error
            warnings.warn(
                f"VGG19 checkpoint download failed validation; retrying once: {error}",
                RuntimeWarning,
                stacklevel=2,
            )

    raise AssertionError("unreachable")


def _expanded_mask(mask: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if mask.ndim != reference.ndim:
        raise ValueError(
            f"Mask and reference must have the same rank, got "
            f"{mask.ndim} and {reference.ndim}"
        )
    if mask.shape[0] != reference.shape[0] or mask.shape[2:] != reference.shape[2:]:
        raise ValueError(
            f"Mask shape {tuple(mask.shape)} is incompatible with "
            f"reference shape {tuple(reference.shape)}"
        )
    if mask.shape[1] == 1:
        return mask.expand(-1, reference.shape[1], -1, -1)
    if mask.shape[1] == reference.shape[1]:
        return mask
    raise ValueError(
        f"Mask must have 1 or {reference.shape[1]} channels, "
        f"received {mask.shape[1]}"
    )


def masked_l1_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Mean absolute error normalized over valid masked color elements."""

    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction shape {tuple(prediction.shape)} does not match "
            f"target shape {tuple(target.shape)}"
        )
    if not prediction.is_floating_point() or not target.is_floating_point():
        raise TypeError("Prediction and target must be floating-point tensors")

    valid = _expanded_mask(mask.to(dtype=prediction.dtype), prediction)
    valid = valid.clamp(0.0, 1.0)
    numerator = (prediction - target).abs().mul(valid).sum()
    denominator = valid.sum()

    # A zero-mask crop should contribute a differentiable zero instead of NaN.
    return numerator / denominator.clamp_min(epsilon)


def masked_opponent_chroma_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    epsilon: float = 1e-8,
    target_chroma_gain: float = 0.0,
) -> torch.Tensor:
    """Masked L1 in two luminance-independent opponent color channels.

    The transform uses the chroma terms from YCoCg:

        Co = 0.5 * (R - B)
        Cg = 0.5 * G - 0.25 * (R + B)

    Equal RGB changes therefore produce zero loss, allowing luminance and
    color saturation to be controlled independently.  ``target_chroma_gain``
    raises the relative weight of saturated target pixels while normalizing by
    the resulting total weight, so it does not implicitly raise the global
    loss scale.  A gain of zero exactly preserves the uniform objective.
    """

    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction shape {tuple(prediction.shape)} does not match "
            f"target shape {tuple(target.shape)}"
        )
    if prediction.ndim != 4 or prediction.shape[1] != 3:
        raise ValueError("Opponent chroma inputs must use [N,3,H,W] layout")
    if not prediction.is_floating_point() or not target.is_floating_point():
        raise TypeError("Prediction and target must be floating-point tensors")
    if target_chroma_gain < 0.0:
        raise ValueError("target_chroma_gain must be non-negative")

    def opponent(value: torch.Tensor) -> torch.Tensor:
        red, green, blue = value.unbind(dim=1)
        co = 0.5 * (red - blue)
        cg = 0.5 * green - 0.25 * (red + blue)
        return torch.stack((co, cg), dim=1)

    prediction_chroma = opponent(prediction)
    target_chroma = opponent(target)
    valid = _expanded_mask(
        mask.to(dtype=prediction.dtype),
        prediction_chroma,
    ).clamp(0.0, 1.0)
    target_magnitude = target_chroma.square().sum(dim=1, keepdim=True).sqrt()
    pixel_weight = 1.0 + float(target_chroma_gain) * target_magnitude
    weighted_valid = valid * pixel_weight
    numerator = (
        (prediction_chroma - target_chroma).abs().mul(weighted_valid).sum()
    )
    return numerator / weighted_valid.sum().clamp_min(epsilon)


def masked_opponent_chroma_direction_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    minimum_target_chroma: float = 0.01,
    epsilon: float = 1e-4,
) -> torch.Tensor:
    """Penalize incorrect opponent-chroma direction on colorful GT pixels.

    Unlike chroma magnitude or RGB reconstruction, this angular term cannot be
    minimized by predicting one dataset-average hue everywhere.  Target chroma
    magnitude weights the mean, and nearly neutral targets are excluded because
    their hue is undefined.
    """

    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction shape {tuple(prediction.shape)} does not match "
            f"target shape {tuple(target.shape)}"
        )
    if prediction.ndim != 4 or prediction.shape[1] != 3:
        raise ValueError("Opponent chroma inputs must use [N,3,H,W] layout")
    if minimum_target_chroma < 0.0:
        raise ValueError("minimum_target_chroma must be non-negative")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")

    def opponent(value: torch.Tensor) -> torch.Tensor:
        red, green, blue = value.unbind(dim=1)
        return torch.stack(
            (
                0.5 * (red - blue),
                0.5 * green - 0.25 * (red + blue),
            ),
            dim=1,
        )

    prediction_chroma = opponent(prediction)
    target_chroma = opponent(target)
    # Add epsilon inside sqrt so the derivative is finite at exactly zero
    # chroma.  Clamping after sqrt would still backpropagate through sqrt(0).
    prediction_magnitude = (
        prediction_chroma.square().sum(dim=1, keepdim=True) + epsilon * epsilon
    ).sqrt()
    target_magnitude = (
        target_chroma.square().sum(dim=1, keepdim=True) + epsilon * epsilon
    ).sqrt()
    cosine = (prediction_chroma * target_chroma).sum(dim=1, keepdim=True) / (
        prediction_magnitude * target_magnitude
    )
    cosine = cosine.clamp(-1.0, 1.0)
    scalar_mask = mask[:, :1].to(dtype=prediction.dtype).clamp(0.0, 1.0)
    colorful = (target_magnitude >= minimum_target_chroma).to(prediction.dtype)
    weight = scalar_mask * colorful * target_magnitude
    return ((1.0 - cosine) * weight).sum() / weight.sum().clamp_min(epsilon)


def masked_feature_l2_loss(
    aligned_student: torch.Tensor,
    teacher: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Mean squared feature error inside a resized reflection mask."""

    if aligned_student.shape != teacher.shape:
        raise ValueError(
            "Aligned student and teacher feature shapes must match, got "
            f"{tuple(aligned_student.shape)} and {tuple(teacher.shape)}"
        )
    if aligned_student.ndim != 4:
        raise ValueError("Feature tensors must use [N,C,H,W] layout")
    if mask.ndim != 4 or mask.shape[0] != aligned_student.shape[0]:
        raise ValueError("Feature mask must use compatible [N,1,H,W] layout")
    scalar_mask = mask[:, :1].to(dtype=aligned_student.dtype)
    if scalar_mask.shape[-2:] != aligned_student.shape[-2:]:
        scalar_mask = F.interpolate(
            scalar_mask,
            size=aligned_student.shape[-2:],
            mode="nearest",
        )
    valid = scalar_mask.expand_as(aligned_student)
    squared_error = (aligned_student - teacher.detach()).square() * valid
    return squared_error.sum() / valid.sum().clamp_min(1.0)


class MaskedL1Loss(nn.Module):
    """Module wrapper around :func:`masked_l1_loss`."""

    def __init__(self, epsilon: float = 1e-8) -> None:
        super().__init__()
        self.epsilon = float(epsilon)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return masked_l1_loss(
            prediction,
            target,
            mask,
            epsilon=self.epsilon,
        )


class MaskedOpponentChromaLoss(nn.Module):
    """Module wrapper around :func:`masked_opponent_chroma_loss`."""

    def __init__(
        self,
        epsilon: float = 1e-8,
        target_chroma_gain: float = 0.0,
    ) -> None:
        super().__init__()
        if target_chroma_gain < 0.0:
            raise ValueError("target_chroma_gain must be non-negative")
        self.epsilon = float(epsilon)
        self.target_chroma_gain = float(target_chroma_gain)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return masked_opponent_chroma_loss(
            prediction,
            target,
            mask,
            epsilon=self.epsilon,
            target_chroma_gain=self.target_chroma_gain,
        )


class MaskedOpponentChromaDirectionLoss(nn.Module):
    """Module wrapper around opponent-chroma angular error."""

    def __init__(
        self,
        minimum_target_chroma: float = 0.01,
        epsilon: float = 1e-4,
    ) -> None:
        super().__init__()
        self.minimum_target_chroma = float(minimum_target_chroma)
        self.epsilon = float(epsilon)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return masked_opponent_chroma_direction_loss(
            prediction,
            target,
            mask,
            minimum_target_chroma=self.minimum_target_chroma,
            epsilon=self.epsilon,
        )


def _expanded_sequence_mask(
    mask: torch.Tensor,
    reference: torch.Tensor,
) -> torch.Tensor:
    if mask.ndim != 5 or reference.ndim != 5:
        raise ValueError(
            "Temporal tensors must use [B,T,C,H,W] layout, got "
            f"mask rank {mask.ndim} and reference rank {reference.ndim}"
        )
    if (
        mask.shape[:2] != reference.shape[:2]
        or mask.shape[3:] != reference.shape[3:]
    ):
        raise ValueError(
            f"Mask shape {tuple(mask.shape)} is incompatible with "
            f"reference shape {tuple(reference.shape)}"
        )
    if mask.shape[2] == 1:
        return mask.expand(-1, -1, reference.shape[2], -1, -1)
    if mask.shape[2] == reference.shape[2]:
        return mask
    raise ValueError(
        f"Mask must have 1 or {reference.shape[2]} channels, "
        f"received {mask.shape[2]}"
    )


def temporal_smape_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    epsilon: float = 1e-3,
) -> torch.Tensor:
    """Symmetric temporal percentage error over adjacent valid reflections.

    ``prediction`` and ``target`` use ``[B,T,C,H,W]`` layout. A temporal pair
    contributes only where both adjacent frames belong to the reflection mask.
    """

    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction shape {tuple(prediction.shape)} does not match "
            f"target shape {tuple(target.shape)}"
        )
    if prediction.ndim != 5:
        raise ValueError(
            "Prediction and target must use [B,T,C,H,W] layout, got "
            f"rank {prediction.ndim}"
        )
    if not prediction.is_floating_point() or not target.is_floating_point():
        raise TypeError("Prediction and target must be floating-point tensors")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    if prediction.shape[1] < 2:
        return prediction.sum() * 0.0

    valid = _expanded_sequence_mask(
        mask.to(dtype=prediction.dtype),
        prediction,
    ).clamp(0.0, 1.0)
    pair_valid = valid[:, 1:] * valid[:, :-1]
    prediction_delta = prediction[:, 1:] - prediction[:, :-1]
    target_delta = target[:, 1:] - target[:, :-1]
    error = (prediction_delta - target_delta).abs()
    scale = prediction_delta.abs() + target_delta.abs() + epsilon
    numerator = (error / scale).mul(pair_valid).sum()

    # A clip without a valid adjacent reflection pair contributes a
    # differentiable zero instead of NaN.
    return numerator / pair_valid.sum().clamp_min(epsilon)


class TemporalSmapeLoss(nn.Module):
    """Module wrapper around :func:`temporal_smape_loss`."""

    def __init__(self, epsilon: float = 1e-3) -> None:
        super().__init__()
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        self.epsilon = float(epsilon)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return temporal_smape_loss(
            prediction,
            target,
            mask,
            epsilon=self.epsilon,
        )


def _gaussian_window(
    channels: int,
    *,
    size: int,
    sigma: float,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    coordinates = torch.arange(size, dtype=dtype, device=device)
    coordinates = coordinates - (size - 1) * 0.5
    kernel_1d = torch.exp(-(coordinates.square()) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    return kernel_2d.expand(channels, 1, size, size).contiguous()


def _masked_ssim_components(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    window: torch.Tensor,
    *,
    data_range: float,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    channels = prediction.shape[1]
    expanded_mask = _expanded_mask(mask, prediction).clamp(0.0, 1.0)
    padding = window.shape[-1] // 2
    local_weight = F.conv2d(
        expanded_mask,
        window,
        padding=padding,
        groups=channels,
    )
    safe_weight = local_weight.clamp_min(epsilon)

    mean_prediction = F.conv2d(
        prediction * expanded_mask,
        window,
        padding=padding,
        groups=channels,
    ) / safe_weight
    mean_target = F.conv2d(
        target * expanded_mask,
        window,
        padding=padding,
        groups=channels,
    ) / safe_weight
    second_prediction = F.conv2d(
        prediction.square() * expanded_mask,
        window,
        padding=padding,
        groups=channels,
    ) / safe_weight
    second_target = F.conv2d(
        target.square() * expanded_mask,
        window,
        padding=padding,
        groups=channels,
    ) / safe_weight
    cross = F.conv2d(
        prediction * target * expanded_mask,
        window,
        padding=padding,
        groups=channels,
    ) / safe_weight

    variance_prediction = (
        second_prediction - mean_prediction.square()
    ).clamp_min(0.0)
    variance_target = (second_target - mean_target.square()).clamp_min(0.0)
    covariance = cross - mean_prediction * mean_target
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    luminance = (
        2.0 * mean_prediction * mean_target + c1
    ) / (mean_prediction.square() + mean_target.square() + c1)
    contrast_structure = (
        2.0 * covariance + c2
    ) / (variance_prediction + variance_target + c2)

    # Local moments use all valid neighbours, while the final mean only uses
    # valid reflection centers.
    center_weight = expanded_mask
    denominator = center_weight.sum().clamp_min(epsilon)
    luminance_mean = (luminance * center_weight).sum() / denominator
    contrast_structure_mean = (
        contrast_structure * center_weight
    ).sum() / denominator
    return luminance_mean, contrast_structure_mean


def _masked_ms_ssim_loss_impl(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    data_range: float = 1.0,
    window_size: int = 11,
    window_sigma: float = 1.5,
    weights: tuple[float, ...] = MS_SSIM_WEIGHTS,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Float32-or-higher implementation of masked five-scale MS-SSIM."""

    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction shape {tuple(prediction.shape)} does not match "
            f"target shape {tuple(target.shape)}"
        )
    if prediction.ndim != 4:
        raise ValueError("MS-SSIM inputs must use [B,C,H,W] layout")
    if data_range <= 0.0:
        raise ValueError("data_range must be positive")
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    if window_sigma <= 0.0:
        raise ValueError("window_sigma must be positive")
    if not weights or any(weight <= 0.0 for weight in weights):
        raise ValueError("MS-SSIM weights must be positive")
    if not prediction.is_floating_point() or not target.is_floating_point():
        raise TypeError("Prediction and target must be floating-point tensors")

    valid = _expanded_mask(mask.to(dtype=prediction.dtype), prediction)
    if float(valid.detach().sum()) <= 0.0:
        return prediction.sum() * 0.0

    maximum_levels = max(
        1,
        min(prediction.shape[-2:]).bit_length(),
    )
    level_count = min(len(weights), maximum_levels)
    level_weights = prediction.new_tensor(weights[:level_count])
    level_weights = level_weights / level_weights.sum()
    window = _gaussian_window(
        prediction.shape[1],
        size=window_size,
        sigma=window_sigma,
        dtype=prediction.dtype,
        device=prediction.device,
    )

    current_prediction = prediction
    current_target = target
    current_mask = mask.to(dtype=prediction.dtype)
    contrast_structures: list[torch.Tensor] = []
    luminance = prediction.new_tensor(1.0)
    for level in range(level_count):
        luminance, contrast_structure = _masked_ssim_components(
            current_prediction,
            current_target,
            current_mask,
            window,
            data_range=data_range,
            epsilon=epsilon,
        )
        if level < level_count - 1:
            contrast_structures.append(contrast_structure.clamp_min(epsilon))
            current_prediction = F.avg_pool2d(
                current_prediction,
                kernel_size=2,
                stride=2,
                ceil_mode=True,
            )
            current_target = F.avg_pool2d(
                current_target,
                kernel_size=2,
                stride=2,
                ceil_mode=True,
            )
            current_mask = F.avg_pool2d(
                current_mask,
                kernel_size=2,
                stride=2,
                ceil_mode=True,
            )

    factors = contrast_structures + [luminance.clamp_min(epsilon)]
    score = torch.prod(
        torch.stack(factors).pow(level_weights),
    ).clamp(0.0, 1.0)
    return 1.0 - score


def masked_ms_ssim_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    data_range: float = 1.0,
    window_size: int = 11,
    window_sigma: float = 1.5,
    weights: tuple[float, ...] = MS_SSIM_WEIGHTS,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Masked five-scale MS-SSIM with AMP-safe float32 accumulation.

    SSIM's masked local moments contain divisions by very small weights.
    Computing them under float16 autocast makes the default ``1e-8`` epsilon
    underflow to zero, producing ``0 / 0`` outside the reflection mask. Keep
    this numerically sensitive reduction in float32 while preserving the
    gradient path back to an autocast model output.
    """

    computation_dtype = (
        torch.float32
        if prediction.dtype in (torch.float16, torch.bfloat16)
        else prediction.dtype
    )
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        return _masked_ms_ssim_loss_impl(
            prediction.to(dtype=computation_dtype),
            target.to(dtype=computation_dtype),
            mask.to(dtype=computation_dtype),
            data_range=data_range,
            window_size=window_size,
            window_sigma=window_sigma,
            weights=weights,
            epsilon=epsilon,
        )


class MaskedMsSsimLoss(nn.Module):
    """Module wrapper around :func:`masked_ms_ssim_loss`."""

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return masked_ms_ssim_loss(prediction, target, mask)


def _make_vgg19_features() -> nn.Sequential:
    configuration: tuple[int | str, ...] = (
        64, 64, "M",
        128, 128, "M",
        256, 256, 256, 256, "M",
        512, 512, 512, 512, "M",
        512, 512, 512, 512, "M",
    )
    layers: list[nn.Module] = []
    input_channels = 3
    for entry in configuration:
        if entry == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            continue
        output_channels = int(entry)
        layers.extend(
            (
                nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=False),
            )
        )
        input_channels = output_channels
    return nn.Sequential(*layers)


class Vgg19FeatureExtractor(nn.Module):
    """Frozen VGG19 feature trunk without a torchvision dependency."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        download_directory: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.features = _make_vgg19_features()
        if weights_path is None:
            state_dict = _load_official_vgg19_weights(download_directory)
        else:
            state_dict = torch.load(
                Path(weights_path),
                map_location="cpu",
                weights_only=True,
            )
        feature_state = {
            key: value
            for key, value in state_dict.items()
            if key.startswith("features.")
        }
        result = self.load_state_dict(feature_state, strict=False)
        if result.missing_keys:
            raise ValueError(
                "VGG19 checkpoint is missing feature tensors: "
                + ", ".join(result.missing_keys[:4])
            )
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.eval()
        self.register_buffer(
            "image_mean",
            torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "image_std",
            torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1),
        )

    def train(self, mode: bool = True) -> Vgg19FeatureExtractor:
        # The pretrained feature extractor always remains frozen/evaluation-only.
        return super().train(False)

    def forward(self, value: torch.Tensor) -> list[torch.Tensor]:
        value = (value - self.image_mean) / self.image_std
        outputs: list[torch.Tensor] = []
        for index, layer in enumerate(self.features):
            value = layer(value)
            if index in VGG19_FEATURE_LAYERS:
                outputs.append(value)
            if index >= VGG19_FEATURE_LAYERS[-1]:
                break
        return outputs


class MaskedVggPerceptualLoss(nn.Module):
    """Masked L1 distance between frozen VGG19 feature activations."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        download_directory: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.extractor = Vgg19FeatureExtractor(
            weights_path,
            download_directory=download_directory,
        )

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if prediction.shape != target.shape:
            raise ValueError(
                f"Prediction shape {tuple(prediction.shape)} does not match "
                f"target shape {tuple(target.shape)}"
            )
        if prediction.ndim != 4 or prediction.shape[1] != 3:
            raise ValueError("VGG inputs must use [B,3,H,W] layout")
        valid = _expanded_mask(
            mask.to(dtype=prediction.dtype),
            prediction,
        ).clamp(0.0, 1.0)
        if float(valid.detach().sum()) <= 0.0:
            return prediction.sum() * 0.0

        prediction_features = self.extractor(prediction * valid)
        with torch.no_grad():
            target_features = self.extractor(target * valid)
        losses: list[torch.Tensor] = []
        for prediction_feature, target_feature in zip(
            prediction_features,
            target_features,
        ):
            feature_mask = F.interpolate(
                mask.to(dtype=prediction.dtype),
                size=prediction_feature.shape[-2:],
                mode="area",
            ).clamp(0.0, 1.0)
            feature_mask = feature_mask.expand(
                -1,
                prediction_feature.shape[1],
                -1,
                -1,
            )
            losses.append(
                ((prediction_feature - target_feature).abs() * feature_mask).sum()
                / feature_mask.sum().clamp_min(1e-8)
            )
        return torch.stack(losses).mean()


class PaperSpatialLoss(nn.Module):
    """Paper spatial objective: 0.9 MS-SSIM plus 0.1 VGG19."""

    def __init__(
        self,
        *,
        ms_ssim_weight: float = 0.9,
        vgg_weight: float = 0.1,
        masked_l1_weight: float = 0.0,
        masked_chroma_weight: float = 0.0,
        masked_chroma_direction_weight: float = 0.0,
        target_chroma_gain: float = 0.0,
        vgg_weights_path: str | Path | None = None,
        vgg_download_directory: str | Path | None = None,
    ) -> None:
        super().__init__()
        if ms_ssim_weight < 0.0 or vgg_weight < 0.0:
            raise ValueError("Spatial component weights must be non-negative")
        if ms_ssim_weight == 0.0 and vgg_weight == 0.0:
            raise ValueError("At least one spatial component must be enabled")
        if min(
            masked_l1_weight,
            masked_chroma_weight,
            masked_chroma_direction_weight,
        ) < 0.0:
            raise ValueError("Auxiliary spatial weights must be non-negative")
        if target_chroma_gain < 0.0:
            raise ValueError("Target chroma gain must be non-negative")
        auxiliary_weight = (
            masked_l1_weight
            + masked_chroma_weight
            + masked_chroma_direction_weight
        )
        if auxiliary_weight > 1.0:
            raise ValueError("Auxiliary spatial weights must sum to at most one")
        self.ms_ssim_weight = float(ms_ssim_weight)
        self.vgg_weight = float(vgg_weight)
        self.masked_l1_weight = float(masked_l1_weight)
        self.masked_chroma_weight = float(masked_chroma_weight)
        self.masked_chroma_direction_weight = float(
            masked_chroma_direction_weight
        )
        self.target_chroma_gain = float(target_chroma_gain)
        self.ms_ssim = MaskedMsSsimLoss()
        self.masked_l1 = MaskedL1Loss()
        self.masked_chroma = MaskedOpponentChromaLoss(
            target_chroma_gain=self.target_chroma_gain
        )
        self.masked_chroma_direction = MaskedOpponentChromaDirectionLoss()
        self.vgg = (
            MaskedVggPerceptualLoss(
                vgg_weights_path,
                download_directory=vgg_download_directory,
            )
            if vgg_weight > 0.0
            else None
        )

    def components(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ms_ssim_loss = self.ms_ssim(prediction, target, mask)
        vgg_loss = (
            self.vgg(prediction, target, mask)
            if self.vgg is not None
            else prediction.sum() * 0.0
        )
        paper_total = (
            self.ms_ssim_weight * ms_ssim_loss
            + self.vgg_weight * vgg_loss
        )
        masked_l1_loss = (
            self.masked_l1(prediction, target, mask)
            if self.masked_l1_weight > 0.0
            else prediction.sum() * 0.0
        )
        masked_chroma_loss = (
            self.masked_chroma(prediction, target, mask)
            if self.masked_chroma_weight > 0.0
            else prediction.sum() * 0.0
        )
        masked_chroma_direction_loss = (
            self.masked_chroma_direction(prediction, target, mask)
            if self.masked_chroma_direction_weight > 0.0
            else prediction.sum() * 0.0
        )
        paper_weight = 1.0 - (
            self.masked_l1_weight
            + self.masked_chroma_weight
            + self.masked_chroma_direction_weight
        )
        total = (
            paper_weight * paper_total
            + self.masked_l1_weight * masked_l1_loss
            + self.masked_chroma_weight * masked_chroma_loss
            + self.masked_chroma_direction_weight
            * masked_chroma_direction_loss
        )
        return total, ms_ssim_loss, vgg_loss

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        total, _, _ = self.components(prediction, target, mask)
        return total
