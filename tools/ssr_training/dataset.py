"""Dataset utilities for the neural SSR training pipeline.

The paper's network consumes 15 channels:

    3 noisy SSR radiance
    4 projected glossy-lobe features
    1 screen-edge factor
    1 normalized reflected hit distance
    3 glossy-motion reprojected history
    3 geometry-motion reprojected history

HDR color tensors are converted to LDR with the same Reinhard operator:

    ldr = hdr / (1 + hdr)

Auxiliary geometric features remain in their exported numeric ranges.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset as TorchDataset
except ImportError:  # The inspection utility only requires NumPy and Pillow.
    torch = None

    class TorchDataset:  # type: ignore[no-redef]
        pass


INPUT_CHANNEL_NAMES = (
    "noisy_ssr_r",
    "noisy_ssr_g",
    "noisy_ssr_b",
    "lobe_major_radius",
    "lobe_minor_radius",
    "lobe_major_direction_x",
    "lobe_major_direction_y",
    "edge_factor",
    "normalized_hit_distance",
    "glossy_history_r",
    "glossy_history_g",
    "glossy_history_b",
    "geometry_history_r",
    "geometry_history_g",
    "geometry_history_b",
)

TARGET_CHANNEL_NAMES = (
    "ground_truth_r",
    "ground_truth_g",
    "ground_truth_b",
)

REQUIRED_TENSORS = (
    "ssr_radiance",
    "ssr_hit_data",
    "ssr_lobe",
    "ssr_history_glossy",
    "ssr_history_geometry",
    "ssr_ground_truth",
)


@dataclass(frozen=True)
class SsrTrainingSample:
    """One frame in channel-first, float32 training layout."""

    input: np.ndarray
    target: np.ndarray
    mask: np.ndarray
    frame_directory: Path
    metadata: dict[str, Any]

    def validate(self) -> None:
        if self.input.ndim != 3 or self.input.shape[0] != len(INPUT_CHANNEL_NAMES):
            raise ValueError(
                f"Expected input shape [15,H,W], received {self.input.shape}"
            )
        expected_spatial_shape = self.input.shape[1:]
        if self.target.shape != (len(TARGET_CHANNEL_NAMES), *expected_spatial_shape):
            raise ValueError(
                "Expected target shape "
                f"[3,{expected_spatial_shape[0]},{expected_spatial_shape[1]}], "
                f"received {self.target.shape}"
            )
        if self.mask.shape != (1, *expected_spatial_shape):
            raise ValueError(
                "Expected mask shape "
                f"[1,{expected_spatial_shape[0]},{expected_spatial_shape[1]}], "
                f"received {self.mask.shape}"
            )

        for name, value in (
            ("input", self.input),
            ("target", self.target),
            ("mask", self.mask),
        ):
            if value.dtype != np.float32:
                raise ValueError(f"{name} must be float32, received {value.dtype}")
            if not np.isfinite(value).all():
                invalid_count = int(value.size - np.isfinite(value).sum())
                raise ValueError(f"{name} contains {invalid_count} NaN/Inf values")

        if np.any((self.mask != 0.0) & (self.mask != 1.0)):
            raise ValueError("Reflection mask must contain only 0 or 1")


def reinhard(hdr: np.ndarray) -> np.ndarray:
    """Apply a finite, non-negative Reinhard transform in float32."""

    value = np.asarray(hdr, dtype=np.float32)
    if not np.isfinite(value).all():
        invalid_count = int(value.size - np.isfinite(value).sum())
        raise ValueError(f"Cannot tone-map an array with {invalid_count} NaN/Inf values")
    value = np.maximum(value, 0.0)
    return value / (1.0 + value)


def discover_frame_directories(root: str | Path) -> list[Path]:
    """Find exported frame directories below a dataset root."""

    root_path = Path(root)
    if (root_path / "metadata.json").is_file():
        return [root_path]
    if not root_path.is_dir():
        raise FileNotFoundError(f"SSR dataset directory does not exist: {root_path}")
    return sorted(
        path.parent
        for path in root_path.rglob("metadata.json")
        if path.parent.is_dir()
    )


def _load_metadata(frame_directory: Path) -> dict[str, Any]:
    metadata_path = frame_directory / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing SSR metadata: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)

    for key in ("width", "height", "layout", "dtype", "tensors"):
        if key not in metadata:
            raise ValueError(f"Metadata is missing required field '{key}'")
    if metadata["layout"] != "HWC":
        raise ValueError(f"Only HWC exports are supported, got {metadata['layout']!r}")
    if metadata["dtype"] != "float16":
        raise ValueError(
            f"Only float16 exports are supported, got {metadata['dtype']!r}"
        )
    if metadata.get("endianness", "little") != "little":
        raise ValueError("Only little-endian SSR exports are supported")
    return metadata


def _tensor_entries(metadata: dict[str, Any]) -> dict[str, dict[str, Any]]:
    entries = {entry["name"]: entry for entry in metadata["tensors"]}
    missing = sorted(set(REQUIRED_TENSORS) - set(entries))
    if missing:
        raise ValueError(f"Metadata is missing required tensors: {', '.join(missing)}")
    return entries


def _load_exported_tensor(
    frame_directory: Path,
    metadata: dict[str, Any],
    entry: dict[str, Any],
) -> np.ndarray:
    height = int(metadata["height"])
    width = int(metadata["width"])
    channels = entry.get("channels", [])
    channel_count = len(channels)
    if channel_count == 0:
        raise ValueError(f"Tensor {entry['name']!r} has no channel declaration")

    tensor_path = frame_directory / entry["file"]
    if not tensor_path.is_file():
        raise FileNotFoundError(f"Missing SSR tensor: {tensor_path}")

    expected_elements = height * width * channel_count
    value = np.fromfile(tensor_path, dtype="<f2")
    if value.size != expected_elements:
        raise ValueError(
            f"{tensor_path.name} contains {value.size} elements; "
            f"expected {expected_elements} for [{height},{width},{channel_count}]"
        )
    value = value.reshape(height, width, channel_count).astype(np.float32)
    if not np.isfinite(value).all():
        invalid_count = int(value.size - np.isfinite(value).sum())
        raise ValueError(f"{tensor_path.name} contains {invalid_count} NaN/Inf values")
    return value


def _should_tone_map(metadata: dict[str, Any], apply_reinhard: bool) -> bool:
    if not apply_reinhard:
        return False
    already_tone_mapped = metadata.get("tone_mapping", "none") != "none"
    is_linear_hdr = metadata.get("color_space", "linear_hdr") == "linear_hdr"
    return is_linear_hdr and not already_tone_mapped


def _crop_chw(
    arrays: Iterable[np.ndarray],
    crop_size: tuple[int, int],
    crop_origin: tuple[int, int],
) -> tuple[np.ndarray, ...]:
    crop_height, crop_width = crop_size
    top, left = crop_origin
    return tuple(
        np.ascontiguousarray(
            value[:, top : top + crop_height, left : left + crop_width]
        )
        for value in arrays
    )


def load_training_sample(
    frame_directory: str | Path,
    *,
    apply_reinhard: bool = True,
    crop_size: int | tuple[int, int] | None = None,
    crop_origin: tuple[int, int] | None = None,
    rng: np.random.Generator | None = None,
) -> SsrTrainingSample:
    """Load and assemble one exported frame.

    Args:
        frame_directory: Directory containing metadata.json and tensor .bin files.
        apply_reinhard: Tone-map linear HDR color inputs and the target.
        crop_size: Optional integer or (height, width) crop.
        crop_origin: Optional (top, left). If omitted, a random crop is selected.
        rng: Random generator used when selecting a crop.
    """

    frame_path = Path(frame_directory)
    metadata = _load_metadata(frame_path)
    entries = _tensor_entries(metadata)
    tensors = {
        name: _load_exported_tensor(frame_path, metadata, entries[name])
        for name in REQUIRED_TENSORS
    }

    radiance = tensors["ssr_radiance"]
    hit_data = tensors["ssr_hit_data"]
    lobe = tensors["ssr_lobe"]
    glossy_history = tensors["ssr_history_glossy"]
    geometry_history = tensors["ssr_history_geometry"]
    ground_truth = tensors["ssr_ground_truth"]

    # Invalid SSR/history samples carry no color signal. Validity remains implicit
    # as zero-filled RGB so the paper's input stays exactly 15 channels.
    noisy_rgb = radiance[..., :3] * (radiance[..., 3:4] > 0.5)
    glossy_rgb = glossy_history[..., :3] * (glossy_history[..., 3:4] > 0.5)
    geometry_rgb = geometry_history[..., :3] * (
        geometry_history[..., 3:4] > 0.5
    )
    target_rgb = ground_truth[..., :3]
    reflection_mask = (ground_truth[..., 3:4] > 0.5).astype(np.float32)

    if _should_tone_map(metadata, apply_reinhard):
        noisy_rgb = reinhard(noisy_rgb)
        glossy_rgb = reinhard(glossy_rgb)
        geometry_rgb = reinhard(geometry_rgb)
        target_rgb = reinhard(target_rgb)
    else:
        noisy_rgb = noisy_rgb.astype(np.float32, copy=False)
        glossy_rgb = glossy_rgb.astype(np.float32, copy=False)
        geometry_rgb = geometry_rgb.astype(np.float32, copy=False)
        target_rgb = target_rgb.astype(np.float32, copy=False)

    # Plobe={major radius, minor radius, major direction.xy}, followed by
    # ledge and lhit. Do not mask these priors with the SSR hit mask: they also
    # describe pixels whose reflection information is missing.
    input_hwc = np.concatenate(
        (
            noisy_rgb,
            lobe[..., :4],
            hit_data[..., 3:4],
            hit_data[..., 2:3],
            glossy_rgb,
            geometry_rgb,
        ),
        axis=-1,
    )

    input_chw = np.ascontiguousarray(input_hwc.transpose(2, 0, 1), dtype=np.float32)
    target_chw = np.ascontiguousarray(
        target_rgb.transpose(2, 0, 1), dtype=np.float32
    )
    mask_chw = np.ascontiguousarray(
        reflection_mask.transpose(2, 0, 1), dtype=np.float32
    )

    if crop_size is not None:
        if isinstance(crop_size, int):
            requested_crop = (crop_size, crop_size)
        else:
            requested_crop = (int(crop_size[0]), int(crop_size[1]))
        crop_height, crop_width = requested_crop
        height, width = input_chw.shape[1:]
        if crop_height <= 0 or crop_width <= 0:
            raise ValueError(f"Crop size must be positive, got {requested_crop}")
        if crop_height > height or crop_width > width:
            raise ValueError(
                f"Crop {requested_crop} does not fit frame {(height, width)}"
            )

        if crop_origin is None:
            generator = rng if rng is not None else np.random.default_rng()
            top = int(generator.integers(0, height - crop_height + 1))
            left = int(generator.integers(0, width - crop_width + 1))
            selected_origin = (top, left)
        else:
            selected_origin = (int(crop_origin[0]), int(crop_origin[1]))
            top, left = selected_origin
            if (
                top < 0
                or left < 0
                or top + crop_height > height
                or left + crop_width > width
            ):
                raise ValueError(
                    f"Crop origin {selected_origin} with size {requested_crop} "
                    f"does not fit frame {(height, width)}"
                )

        input_chw, target_chw, mask_chw = _crop_chw(
            (input_chw, target_chw, mask_chw),
            requested_crop,
            selected_origin,
        )

    sample = SsrTrainingSample(
        input=input_chw,
        target=target_chw,
        mask=mask_chw,
        frame_directory=frame_path,
        metadata=metadata,
    )
    sample.validate()
    return sample


class SsrFrameDataset(TorchDataset):
    """PyTorch-compatible dataset for independent SSR frames.

    This class is intentionally frame-based. A later recurrent dataset should
    group continuous 10-frame clips and feed back previous network outputs.
    """

    def __init__(
        self,
        frame_directories: str | Path | Sequence[str | Path],
        *,
        crop_size: int | tuple[int, int] | None = 256,
        apply_reinhard: bool = True,
        seed: int | None = None,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required to use SsrFrameDataset")

        if isinstance(frame_directories, (str, Path)):
            self.frame_directories = discover_frame_directories(frame_directories)
        else:
            self.frame_directories = [Path(path) for path in frame_directories]
        if not self.frame_directories:
            raise ValueError("No SSR frame directories were provided")

        self.crop_size = crop_size
        self.apply_reinhard = apply_reinhard
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.frame_directories)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = load_training_sample(
            self.frame_directories[index],
            apply_reinhard=self.apply_reinhard,
            crop_size=self.crop_size,
            rng=self.rng,
        )
        return {
            "input": torch.from_numpy(sample.input),
            "target": torch.from_numpy(sample.target),
            "mask": torch.from_numpy(sample.mask),
            "frame_directory": str(sample.frame_directory),
        }
