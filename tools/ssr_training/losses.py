"""Loss functions for neural SSR training."""

from __future__ import annotations

import torch
from torch import nn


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
