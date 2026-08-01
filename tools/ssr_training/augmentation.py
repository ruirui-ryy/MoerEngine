"""Temporally consistent spatial augmentation for recurrent SSR clips."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import Dataset


def _transform_spatial(
    value: torch.Tensor,
    *,
    rotation_quadrants: int,
    horizontal_flip: bool,
    vertical_flip: bool,
) -> torch.Tensor:
    result = torch.rot90(
        value,
        rotation_quadrants % 4,
        dims=(-2, -1),
    )
    if horizontal_flip:
        result = torch.flip(result, dims=(-1,))
    if vertical_flip:
        result = torch.flip(result, dims=(-2,))
    return result


def _transform_xy(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    rotation_quadrants: int,
    horizontal_flip: bool,
    vertical_flip: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    for _ in range(rotation_quadrants % 4):
        x, y = y, -x
    if horizontal_flip:
        x = -x
    if vertical_flip:
        y = -y
    return x, y


def _transform_grid(
    grid: torch.Tensor,
    valid: torch.Tensor,
    *,
    rotation_quadrants: int,
    horizontal_flip: bool,
    vertical_flip: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    transformed_valid = _transform_spatial(
        valid,
        rotation_quadrants=rotation_quadrants,
        horizontal_flip=horizontal_flip,
        vertical_flip=vertical_flip,
    )
    grid_channels = _transform_spatial(
        grid.movedim(-1, -3),
        rotation_quadrants=rotation_quadrants,
        horizontal_flip=horizontal_flip,
        vertical_flip=vertical_flip,
    ).movedim(-3, -1)
    x, y = _transform_xy(
        grid_channels[..., 0],
        grid_channels[..., 1],
        rotation_quadrants=rotation_quadrants,
        horizontal_flip=horizontal_flip,
        vertical_flip=vertical_flip,
    )
    transformed_grid = torch.stack((x, y), dim=-1)
    transformed_grid = torch.where(
        transformed_valid.movedim(-3, -1) > 0.5,
        transformed_grid,
        torch.full_like(transformed_grid, 2.0),
    )
    return transformed_grid.contiguous(), transformed_valid.contiguous()


def augment_sequence_sample(
    sample: dict[str, Any],
    *,
    rotation_quadrants: int = 0,
    horizontal_flip: bool = False,
    vertical_flip: bool = False,
) -> dict[str, Any]:
    """Apply one transform to all frames, vectors, and reprojection grids."""

    rotation_quadrants %= 4
    result = dict(sample)
    for name in ("current", "target", "mask"):
        result[name] = _transform_spatial(
            sample[name],
            rotation_quadrants=rotation_quadrants,
            horizontal_flip=horizontal_flip,
            vertical_flip=vertical_flip,
        ).contiguous()

    # Channels 5 and 6 of current are the projected glossy-lobe direction.
    direction_x, direction_y = _transform_xy(
        result["current"][:, 5].clone(),
        result["current"][:, 6].clone(),
        rotation_quadrants=rotation_quadrants,
        horizontal_flip=horizontal_flip,
        vertical_flip=vertical_flip,
    )
    result["current"][:, 5] = direction_x
    result["current"][:, 6] = direction_y

    for prefix in ("glossy", "geometry"):
        transformed_grid, transformed_valid = _transform_grid(
            sample[f"{prefix}_grid"],
            sample[f"{prefix}_valid"],
            rotation_quadrants=rotation_quadrants,
            horizontal_flip=horizontal_flip,
            vertical_flip=vertical_flip,
        )
        result[f"{prefix}_grid"] = transformed_grid
        result[f"{prefix}_valid"] = transformed_valid

    result["augmentation"] = {
        "rotation_quadrants": rotation_quadrants,
        "horizontal_flip": horizontal_flip,
        "vertical_flip": vertical_flip,
    }
    return result


class AugmentedSsrSequenceDataset(Dataset):
    """Apply random, clip-consistent rotations and flips to a base dataset."""

    def __init__(
        self,
        dataset: Dataset,
        *,
        rotation_enabled: bool = True,
        horizontal_flip_probability: float = 0.5,
        vertical_flip_probability: float = 0.5,
    ) -> None:
        if not 0.0 <= horizontal_flip_probability <= 1.0:
            raise ValueError("horizontal_flip_probability must be in [0,1]")
        if not 0.0 <= vertical_flip_probability <= 1.0:
            raise ValueError("vertical_flip_probability must be in [0,1]")
        self.dataset = dataset
        self.rotation_enabled = rotation_enabled
        self.horizontal_flip_probability = horizontal_flip_probability
        self.vertical_flip_probability = vertical_flip_probability

    def __len__(self) -> int:
        return len(self.dataset)  # type: ignore[arg-type]

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.dataset[index]
        rotation = (
            int(torch.randint(0, 4, ()).item())
            if self.rotation_enabled
            else 0
        )
        horizontal_flip = bool(
            torch.rand(()).item() < self.horizontal_flip_probability
        )
        vertical_flip = bool(
            torch.rand(()).item() < self.vertical_flip_probability
        )
        return augment_sequence_sample(
            sample,
            rotation_quadrants=rotation,
            horizontal_flip=horizontal_flip,
            vertical_flip=vertical_flip,
        )
