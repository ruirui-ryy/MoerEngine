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

CURRENT_FEATURE_CHANNEL_NAMES = INPUT_CHANNEL_NAMES[:9]

REQUIRED_TENSORS = (
    "ssr_radiance",
    "ssr_hit_data",
    "ssr_lobe",
    "ssr_history_glossy",
    "ssr_history_geometry",
    "ssr_ground_truth",
)

REPROJECTION_TENSORS = (
    "ssr_reprojection_glossy",
    "ssr_reprojection_geometry",
)

EXPECTED_SSR_RADIANCE_CONTRACT = "primary_indirect_specular_contribution"
EXPECTED_RASTER_DIRECT_LIGHTING_CONTRACT = "gt_aligned_diffuse_specular"
EXPECTED_GT_INSTANCE_TRANSFORM_CONTRACT = "vulkan_row_major_object_to_world_v1"
EXPECTED_GT_MATERIAL_CONTRACT = "raster_aligned_bc5_orm_v1"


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


@dataclass(frozen=True)
class SsrTrainingSequence:
    """One recurrent clip with crop-adjusted previous-frame sampling grids."""

    current: np.ndarray
    target: np.ndarray
    mask: np.ndarray
    glossy_grid: np.ndarray
    geometry_grid: np.ndarray
    glossy_valid: np.ndarray
    geometry_valid: np.ndarray
    frame_directories: tuple[Path, ...]
    sequence_directory: Path
    crop_origin: tuple[int, int]
    crop_sampling_category: str

    def validate(self) -> None:
        if self.current.ndim != 4:
            raise ValueError(f"Expected current [T,C,H,W], got {self.current.shape}")
        frame_count, channel_count, height, width = self.current.shape
        if channel_count != len(CURRENT_FEATURE_CHANNEL_NAMES):
            raise ValueError(
                f"Expected {len(CURRENT_FEATURE_CHANNEL_NAMES)} current channels, "
                f"got {channel_count}"
            )
        expected_shapes = {
            "target": (frame_count, 3, height, width),
            "mask": (frame_count, 1, height, width),
            "glossy_grid": (frame_count, height, width, 2),
            "geometry_grid": (frame_count, height, width, 2),
            "glossy_valid": (frame_count, 1, height, width),
            "geometry_valid": (frame_count, 1, height, width),
        }
        for name, expected_shape in expected_shapes.items():
            value = getattr(self, name)
            if value.shape != expected_shape:
                raise ValueError(
                    f"Expected {name} shape {expected_shape}, got {value.shape}"
                )
        for name in (
            "current",
            "target",
            "mask",
            "glossy_grid",
            "geometry_grid",
            "glossy_valid",
            "geometry_valid",
        ):
            value = getattr(self, name)
            if value.dtype != np.float32:
                raise ValueError(f"{name} must be float32, got {value.dtype}")
            if not np.isfinite(value).all():
                invalid_count = int(value.size - np.isfinite(value).sum())
                raise ValueError(f"{name} contains {invalid_count} NaN/Inf values")
        for name in ("mask", "glossy_valid", "geometry_valid"):
            value = getattr(self, name)
            if np.any((value != 0.0) & (value != 1.0)):
                raise ValueError(f"{name} must contain only 0 or 1")
        if np.count_nonzero(self.glossy_valid[0]) != 0:
            raise ValueError("The first local clip frame must have invalid glossy history")
        if np.count_nonzero(self.geometry_valid[0]) != 0:
            raise ValueError("The first local clip frame must have invalid geometry history")
        for grid_name, valid_name in (
            ("glossy_grid", "glossy_valid"),
            ("geometry_grid", "geometry_valid"),
        ):
            grid = getattr(self, grid_name)
            valid = getattr(self, valid_name).transpose(0, 2, 3, 1) > 0.5
            if np.any(np.abs(grid[valid.repeat(2, axis=3)]) > 1.0001):
                raise ValueError(f"{grid_name} contains an out-of-range valid sample")
        if len(self.frame_directories) != frame_count:
            raise ValueError("Frame directory count does not match tensor length")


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


def discover_sequence_directories(root: str | Path) -> list[Path]:
    """Find directories containing a sequence.json manifest."""

    root_path = Path(root)
    if (root_path / "sequence.json").is_file():
        return [root_path]
    if not root_path.is_dir():
        raise FileNotFoundError(f"SSR dataset directory does not exist: {root_path}")
    return sorted(
        path.parent
        for path in root_path.rglob("sequence.json")
        if path.parent.is_dir()
    )


def is_recurrent_sequence_directory(path: str | Path) -> bool:
    """Return whether a sequence exports both recurrent reprojection maps."""

    sequence_directory = Path(path)
    manifest_path = sequence_directory / "sequence.json"
    if not manifest_path.is_file():
        return False
    try:
        with manifest_path.open("r", encoding="utf-8") as stream:
            manifest = json.load(stream)
        frames = manifest.get("frames", [])
        if not frames:
            return False
        first_frame = min(frames, key=lambda entry: int(entry["index"]))
        metadata_path = (
            sequence_directory
            / str(first_frame["directory"])
            / "metadata.json"
        )
        with metadata_path.open("r", encoding="utf-8") as stream:
            metadata = json.load(stream)
        tensor_names = {
            str(entry["name"])
            for entry in metadata.get("tensors", [])
        }
        return set(REPROJECTION_TENSORS).issubset(tensor_names)
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
        return False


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


def _open_exported_tensor(
    frame_directory: Path,
    metadata: dict[str, Any],
    entry: dict[str, Any],
) -> np.memmap:
    height = int(metadata["height"])
    width = int(metadata["width"])
    channel_count = len(entry.get("channels", []))
    if channel_count == 0:
        raise ValueError(f"Tensor {entry['name']!r} has no channel declaration")

    tensor_path = frame_directory / entry["file"]
    if not tensor_path.is_file():
        raise FileNotFoundError(f"Missing SSR tensor: {tensor_path}")
    expected_bytes = height * width * channel_count * np.dtype("<f2").itemsize
    actual_bytes = tensor_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"{tensor_path.name} contains {actual_bytes} bytes; "
            f"expected {expected_bytes} for [{height},{width},{channel_count}]"
        )
    return np.memmap(
        tensor_path,
        mode="r",
        dtype="<f2",
        shape=(height, width, channel_count),
    )


def _load_exported_tensor_region(
    frame_directory: Path,
    metadata: dict[str, Any],
    entry: dict[str, Any],
    crop_origin: tuple[int, int],
    crop_size: tuple[int, int],
) -> np.ndarray:
    top, left = crop_origin
    crop_height, crop_width = crop_size
    tensor = _open_exported_tensor(frame_directory, metadata, entry)
    value = np.asarray(
        tensor[top : top + crop_height, left : left + crop_width],
        dtype=np.float32,
    )
    value = np.ascontiguousarray(value)
    if not np.isfinite(value).all():
        invalid_count = int(value.size - np.isfinite(value).sum())
        raise ValueError(
            f"{entry['file']} crop contains {invalid_count} NaN/Inf values"
        )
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
    transform_contract = metadata.get("ground_truth_instance_transform_contract")
    if transform_contract != EXPECTED_GT_INSTANCE_TRANSFORM_CONTRACT:
        raise ValueError(
            f"{frame_path / 'metadata.json'} uses GT instance-transform contract "
            f"{transform_contract or 'legacy_transposed_tlas_instances'!r}; training "
            f"requires {EXPECTED_GT_INSTANCE_TRANSFORM_CONTRACT!r}. Re-export after "
            "the Vulkan TLAS object-to-world transform fix."
        )
    material_contract = metadata.get("ground_truth_material_contract")
    if material_contract != EXPECTED_GT_MATERIAL_CONTRACT:
        raise ValueError(
            f"{frame_path / 'metadata.json'} uses GT material contract "
            f"{material_contract or 'legacy_rt_material_sampling'!r}; training "
            f"requires {EXPECTED_GT_MATERIAL_CONTRACT!r}. Re-export after the "
            "Raster-aligned RT normal and metal/rough sampling fix."
        )
    if metadata.get("diagnostic_constant_incident_radiance", False):
        raise ValueError(
            f"{frame_path / 'metadata.json'} is a constant-radiance diagnostic "
            "capture, not training data. Disable the diagnostic and re-export it."
        )
    if metadata.get("diagnostic_radiance_decomposition", False):
        raise ValueError(
            f"{frame_path / 'metadata.json'} is an SSR radiance-decomposition "
            "diagnostic capture, not training data. Disable the diagnostic and "
            "re-export it for training."
        )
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
    """PyTorch-compatible dataset for independent SSR baseline frames."""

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


@dataclass(frozen=True)
class _SequenceClip:
    sequence_directory: Path
    frame_directories: tuple[Path, ...]
    start_frame: int


def _load_sequence_frame_directories(sequence_directory: Path) -> tuple[Path, ...]:
    manifest_path = sequence_directory / "sequence.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing sequence manifest: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)

    if manifest.get("format") != "moer_ssr_sequence_v1":
        raise ValueError(
            f"Unsupported SSR sequence format in {manifest_path}: "
            f"{manifest.get('format')!r}"
        )
    radiance_contract = manifest.get("ssr_radiance_contract")
    if radiance_contract != EXPECTED_SSR_RADIANCE_CONTRACT:
        raise ValueError(
            f"Sequence {manifest_path} uses SSR radiance contract "
            f"{radiance_contract or 'legacy_unweighted_hit_radiance'!r}; "
            f"recurrent training requires {EXPECTED_SSR_RADIANCE_CONTRACT!r}. "
            "Re-export this sequence with the current renderer and do not mix "
            "legacy hit-radiance captures with contribution-space targets."
        )
    direct_lighting_contract = manifest.get("raster_direct_lighting_contract")
    if direct_lighting_contract != EXPECTED_RASTER_DIRECT_LIGHTING_CONTRACT:
        raise ValueError(
            f"Sequence {manifest_path} uses Raster direct-lighting contract "
            f"{direct_lighting_contract or 'legacy_specular_only'!r}; recurrent "
            f"training requires {EXPECTED_RASTER_DIRECT_LIGHTING_CONTRACT!r}. "
            "Re-export after the Raster BRDF fix and do not mix legacy inputs."
        )
    transform_contract = manifest.get("ground_truth_instance_transform_contract")
    if transform_contract != EXPECTED_GT_INSTANCE_TRANSFORM_CONTRACT:
        raise ValueError(
            f"Sequence {manifest_path} uses GT instance-transform contract "
            f"{transform_contract or 'legacy_transposed_tlas_instances'!r}; recurrent "
            f"training requires {EXPECTED_GT_INSTANCE_TRANSFORM_CONTRACT!r}. "
            "Re-export after the Vulkan TLAS object-to-world transform fix."
        )
    material_contract = manifest.get("ground_truth_material_contract")
    if material_contract != EXPECTED_GT_MATERIAL_CONTRACT:
        raise ValueError(
            f"Sequence {manifest_path} uses GT material contract "
            f"{material_contract or 'legacy_rt_material_sampling'!r}; recurrent "
            f"training requires {EXPECTED_GT_MATERIAL_CONTRACT!r}. Re-export after "
            "the Raster-aligned RT normal and metal/rough sampling fix."
        )
    if manifest.get("diagnostic_constant_incident_radiance", False):
        raise ValueError(
            f"{manifest_path} is an SSR radiance diagnostic capture, "
            "not a training sequence. Disable the diagnostic and re-export it."
        )
    if manifest.get("diagnostic_radiance_decomposition", False):
        raise ValueError(
            f"{manifest_path} is an SSR radiance-decomposition diagnostic capture, "
            "not a training sequence. Disable the diagnostic and re-export it."
        )
    frame_entries = manifest.get("frames")
    if not isinstance(frame_entries, list) or not frame_entries:
        raise ValueError(f"Sequence contains no frames: {manifest_path}")
    frame_entries = sorted(frame_entries, key=lambda entry: int(entry["index"]))
    expected_indices = list(range(len(frame_entries)))
    actual_indices = [int(entry["index"]) for entry in frame_entries]
    if actual_indices != expected_indices:
        raise ValueError(
            f"Sequence frame indices must be contiguous from zero, got {actual_indices}"
        )
    declared_count = int(manifest.get("frame_count", len(frame_entries)))
    if declared_count != len(frame_entries):
        raise ValueError(
            f"sequence.json declares {declared_count} frames but lists "
            f"{len(frame_entries)}"
        )

    directories = tuple(
        sequence_directory / str(entry["directory"])
        for entry in frame_entries
    )
    missing = [path for path in directories if not (path / "metadata.json").is_file()]
    if missing:
        raise FileNotFoundError(
            "Sequence frame metadata is missing: "
            + ", ".join(str(path) for path in missing)
        )
    return directories


def _normalize_crop_size(
    crop_size: int | tuple[int, int] | None,
    frame_size: tuple[int, int],
) -> tuple[int, int]:
    height, width = frame_size
    if crop_size is None:
        return height, width
    if isinstance(crop_size, int):
        result = crop_size, crop_size
    else:
        result = int(crop_size[0]), int(crop_size[1])
    if result[0] <= 0 or result[1] <= 0:
        raise ValueError(f"Crop size must be positive, got {result}")
    if result[0] > height or result[1] > width:
        raise ValueError(f"Crop {result} does not fit frame {(height, width)}")
    return result


def _random_origin_containing_pixel(
    y: int,
    x: int,
    frame_size: tuple[int, int],
    crop_size: tuple[int, int],
    rng: np.random.Generator,
) -> tuple[int, int]:
    height, width = frame_size
    crop_height, crop_width = crop_size
    minimum_top = max(0, y - crop_height + 1)
    maximum_top = min(y, height - crop_height)
    minimum_left = max(0, x - crop_width + 1)
    maximum_left = min(x, width - crop_width)
    top = int(rng.integers(minimum_top, maximum_top + 1))
    left = int(rng.integers(minimum_left, maximum_left + 1))
    return top, left


def _choose_sequence_crop_origin(
    ground_truth_maps: Sequence[np.ndarray],
    ground_truth_masks: Sequence[np.ndarray],
    tone_map_targets: Sequence[bool],
    frame_size: tuple[int, int],
    crop_size: tuple[int, int],
    rng: np.random.Generator,
    minimum_mask_fraction: float,
    attempts: int,
    sampling_category: str,
) -> tuple[int, int]:
    height, width = frame_size
    crop_height, crop_width = crop_size
    if crop_size == frame_size:
        return 0, 0

    reflective_indices = [
        np.flatnonzero(np.asarray(mask) > 0.5)
        for mask in ground_truth_masks
    ]
    nonempty_indices = [indices for indices in reflective_indices if indices.size]
    if sampling_category not in ("mask", "high_energy", "high_chroma", "dark"):
        raise ValueError(f"Unsupported crop sampling category {sampling_category!r}")

    best_origin: tuple[int, int] | None = None
    fallback_origin: tuple[int, int] | None = None
    best_fraction = -1.0
    best_score = (
        -float("inf")
        if sampling_category in ("high_energy", "high_chroma")
        else float("inf")
    )
    for _ in range(max(attempts, 1)):
        if not nonempty_indices:
            top = int(rng.integers(0, height - crop_height + 1))
            left = int(rng.integers(0, width - crop_width + 1))
            candidate = top, left
        else:
            indices = nonempty_indices[int(rng.integers(0, len(nonempty_indices)))]
            flat_index = int(indices[int(rng.integers(0, indices.size))])
            selected_pixel = divmod(flat_index, width)
            candidate = _random_origin_containing_pixel(
                selected_pixel[0],
                selected_pixel[1],
                frame_size,
                crop_size,
                rng,
            )

        top, left = candidate
        mask_count = 0
        target_energy = 0.0
        target_chroma = 0.0
        for ground_truth, should_tone_map in zip(
            ground_truth_maps,
            tone_map_targets,
        ):
            region = np.asarray(
                ground_truth[
                    top : top + crop_height,
                    left : left + crop_width,
                ],
                dtype=np.float32,
            )
            region_mask = region[..., 3] > 0.5
            current_mask_count = int(region_mask.sum())
            mask_count += current_mask_count
            if current_mask_count == 0 or sampling_category == "mask":
                continue
            rgb = np.maximum(region[..., :3], 0.0)
            if should_tone_map:
                rgb = rgb / (1.0 + rgb)
            luminance = (
                rgb[..., 0] * 0.2126
                + rgb[..., 1] * 0.7152
                + rgb[..., 2] * 0.0722
            )
            target_energy += float(luminance[region_mask].sum())
            co = 0.5 * (rgb[..., 0] - rgb[..., 2])
            cg = 0.5 * rgb[..., 1] - 0.25 * (
                rgb[..., 0] + rgb[..., 2]
            )
            chroma_magnitude = np.sqrt(co * co + cg * cg)
            target_chroma += float(chroma_magnitude[region_mask].sum())

        total_pixels = len(ground_truth_masks) * crop_height * crop_width
        average_fraction = mask_count / max(total_pixels, 1)
        if average_fraction > best_fraction:
            best_fraction = average_fraction
            fallback_origin = candidate
        if (
            sampling_category == "mask"
            and average_fraction >= minimum_mask_fraction
        ):
            return candidate
        if average_fraction < minimum_mask_fraction:
            continue

        average_score = (
            target_chroma if sampling_category == "high_chroma" else target_energy
        ) / max(mask_count, 1)
        is_better_score = (
            average_score > best_score
            if sampling_category in ("high_energy", "high_chroma")
            else average_score < best_score
        )
        if is_better_score:
            best_score = average_score
            best_origin = candidate

    if best_origin is None:
        best_origin = fallback_origin
    if best_origin is None:
        raise RuntimeError("Failed to select an SSR sequence crop")
    return best_origin


def _crop_reprojection_grid(
    reprojection: np.ndarray,
    metadata_history_valid: bool,
    full_size: tuple[int, int],
    crop_origin: tuple[int, int],
    crop_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    full_height, full_width = full_size
    top, left = crop_origin
    crop_height, crop_width = crop_size

    crop_uv = np.empty((*reprojection.shape[:2], 2), dtype=np.float32)
    crop_uv[..., 0] = (
        reprojection[..., 0] * float(full_width) - float(left)
    ) / float(crop_width)
    crop_uv[..., 1] = (
        reprojection[..., 1] * float(full_height) - float(top)
    ) / float(crop_height)

    valid = (
        (reprojection[..., 2:3] > 0.5)
        & metadata_history_valid
        & (crop_uv[..., 0:1] >= 0.0)
        & (crop_uv[..., 0:1] <= 1.0)
        & (crop_uv[..., 1:2] >= 0.0)
        & (crop_uv[..., 1:2] <= 1.0)
    )
    # With align_corners=False, texture UV maps directly to PyTorch's
    # normalized grid through grid = uv * 2 - 1. Invalid samples use 2,
    # which is outside the image and therefore produces zero padding.
    grid = crop_uv * 2.0 - 1.0
    grid = np.where(valid, grid, 2.0).astype(np.float32, copy=False)
    valid_chw = np.ascontiguousarray(
        valid.transpose(2, 0, 1),
        dtype=np.float32,
    )
    return np.ascontiguousarray(grid), valid_chw


def load_training_sequence(
    frame_directories: Sequence[str | Path],
    *,
    sequence_directory: str | Path,
    crop_size: int | tuple[int, int] | None = 256,
    crop_origin: tuple[int, int] | None = None,
    apply_reinhard: bool = True,
    minimum_mask_fraction: float = 0.01,
    crop_attempts: int = 32,
    crop_sampling_category: str = "mask",
    rng: np.random.Generator | None = None,
) -> SsrTrainingSequence:
    """Load a recurrent clip using one spatial crop for every frame.

    Reprojection maps are converted from full-frame [0,1] texture UVs to
    crop-local PyTorch grids in [-1,1]. Samples whose previous UV falls
    outside the crop are marked invalid because that history is unavailable
    to a cropped recurrent prediction.
    """

    frames = tuple(Path(path) for path in frame_directories)
    if not frames:
        raise ValueError("A training sequence must contain at least one frame")
    generator = rng if rng is not None else np.random.default_rng()

    frame_metadata: list[dict[str, Any]] = []
    frame_entries: list[dict[str, dict[str, Any]]] = []
    sequence_indices: list[int] = []
    for frame_directory in frames:
        metadata = _load_metadata(frame_directory)
        entries = _tensor_entries(metadata)
        missing_reprojections = sorted(set(REPROJECTION_TENSORS) - set(entries))
        if missing_reprojections:
            raise ValueError(
                f"{frame_directory} is missing recurrent reprojection tensors: "
                + ", ".join(missing_reprojections)
            )
        sequence_indices.append(
            int(metadata.get("sequence_frame_index", len(sequence_indices)))
        )
        frame_metadata.append(metadata)
        frame_entries.append(entries)
    expected_indices = list(
        range(sequence_indices[0], sequence_indices[0] + len(sequence_indices))
    )
    if sequence_indices != expected_indices:
        raise ValueError(
            f"Clip frame indices must be contiguous, got {sequence_indices}"
        )

    full_size = (
        int(frame_metadata[0]["height"]),
        int(frame_metadata[0]["width"]),
    )
    if any(
        (int(metadata["height"]), int(metadata["width"])) != full_size
        for metadata in frame_metadata
    ):
        raise ValueError("Every frame in an SSR sequence must have the same size")
    selected_crop_size = _normalize_crop_size(crop_size, full_size)

    ground_truth_maps = [
        _open_exported_tensor(
            frame_directory,
            metadata,
            entries["ssr_ground_truth"],
        )
        for frame_directory, metadata, entries in zip(
            frames,
            frame_metadata,
            frame_entries,
        )
    ]
    ground_truth_masks = [value[..., 3] for value in ground_truth_maps]
    if crop_origin is None:
        selected_crop_origin = _choose_sequence_crop_origin(
            ground_truth_maps,
            ground_truth_masks,
            [
                _should_tone_map(metadata, apply_reinhard)
                for metadata in frame_metadata
            ],
            full_size,
            selected_crop_size,
            generator,
            minimum_mask_fraction,
            crop_attempts,
            crop_sampling_category,
        )
    else:
        selected_crop_origin = int(crop_origin[0]), int(crop_origin[1])
        top, left = selected_crop_origin
        crop_height, crop_width = selected_crop_size
        if (
            top < 0
            or left < 0
            or top + crop_height > full_size[0]
            or left + crop_width > full_size[1]
        ):
            raise ValueError(
                f"Crop origin {selected_crop_origin} with size "
                f"{selected_crop_size} does not fit frame {full_size}"
            )

    current_frames: list[np.ndarray] = []
    target_frames: list[np.ndarray] = []
    mask_frames: list[np.ndarray] = []
    glossy_grids: list[np.ndarray] = []
    geometry_grids: list[np.ndarray] = []
    glossy_valids: list[np.ndarray] = []
    geometry_valids: list[np.ndarray] = []

    for clip_frame_index, (frame_directory, metadata, entries) in enumerate(
        zip(frames, frame_metadata, frame_entries)
    ):
        tensors = {
            name: _load_exported_tensor_region(
                frame_directory,
                metadata,
                entries[name],
                selected_crop_origin,
                selected_crop_size,
            )
            for name in (
                "ssr_radiance",
                "ssr_hit_data",
                "ssr_lobe",
                "ssr_ground_truth",
                *REPROJECTION_TENSORS,
            )
        }
        radiance = tensors["ssr_radiance"]
        hit_data = tensors["ssr_hit_data"]
        lobe = tensors["ssr_lobe"]
        ground_truth = tensors["ssr_ground_truth"]

        noisy_rgb = radiance[..., :3] * (radiance[..., 3:4] > 0.5)
        target_rgb = ground_truth[..., :3]
        if _should_tone_map(metadata, apply_reinhard):
            noisy_rgb = reinhard(noisy_rgb)
            target_rgb = reinhard(target_rgb)
        current_hwc = np.concatenate(
            (
                noisy_rgb,
                lobe[..., :4],
                hit_data[..., 3:4],
                hit_data[..., 2:3],
            ),
            axis=-1,
        )
        current_frames.append(
            np.ascontiguousarray(current_hwc.transpose(2, 0, 1), dtype=np.float32)
        )
        target_frames.append(
            np.ascontiguousarray(target_rgb.transpose(2, 0, 1), dtype=np.float32)
        )
        mask_frames.append(
            np.ascontiguousarray(
                (ground_truth[..., 3:4] > 0.5).transpose(2, 0, 1),
                dtype=np.float32,
            )
        )

        # A randomly selected clip has no prediction preceding its local frame
        # zero, even when that frame was not the start of the exported sequence.
        declared_history_valid = (
            clip_frame_index > 0
            and bool(metadata.get("history_valid", False))
        )
        glossy_grid, glossy_valid = _crop_reprojection_grid(
            tensors["ssr_reprojection_glossy"],
            declared_history_valid,
            full_size,
            selected_crop_origin,
            selected_crop_size,
        )
        geometry_grid, geometry_valid = _crop_reprojection_grid(
            tensors["ssr_reprojection_geometry"],
            declared_history_valid,
            full_size,
            selected_crop_origin,
            selected_crop_size,
        )
        glossy_grids.append(glossy_grid)
        geometry_grids.append(geometry_grid)
        glossy_valids.append(glossy_valid)
        geometry_valids.append(geometry_valid)

    sequence = SsrTrainingSequence(
        current=np.ascontiguousarray(np.stack(current_frames)),
        target=np.ascontiguousarray(np.stack(target_frames)),
        mask=np.ascontiguousarray(np.stack(mask_frames)),
        glossy_grid=np.ascontiguousarray(np.stack(glossy_grids)),
        geometry_grid=np.ascontiguousarray(np.stack(geometry_grids)),
        glossy_valid=np.ascontiguousarray(np.stack(glossy_valids)),
        geometry_valid=np.ascontiguousarray(np.stack(geometry_valids)),
        frame_directories=frames,
        sequence_directory=Path(sequence_directory),
        crop_origin=selected_crop_origin,
        crop_sampling_category=crop_sampling_category,
    )
    sequence.validate()
    return sequence


class SsrSequenceDataset(TorchDataset):
    """Dataset of contiguous clips for recurrent neural SSR training.

    Each item contains nine current-frame channels plus two sampling grids.
    The training loop should warp the previous network output with both grids,
    mask each result with its validity tensor, and concatenate the resulting
    six history channels with ``current`` to form the paper's 15-channel input.
    """

    def __init__(
        self,
        sequence_directories: str | Path | Sequence[str | Path],
        *,
        clip_length: int | None = 10,
        clip_stride: int = 1,
        crop_size: int | tuple[int, int] | None = 256,
        apply_reinhard: bool = True,
        minimum_mask_fraction: float = 0.01,
        crop_attempts: int = 32,
        crop_sampling: str = "mask",
        mask_crop_probability: float = 0.6,
        high_energy_crop_probability: float = 0.3,
        high_chroma_crop_probability: float = 0.0,
        dark_crop_probability: float = 0.1,
        deployment_scale_probability: float = 0.0,
        deployment_scale_factor: int = 4,
        seed: int | None = None,
        random_crop_each_access: bool = True,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required to use SsrSequenceDataset")
        if clip_length is not None and clip_length <= 0:
            raise ValueError("clip_length must be positive or None")
        if clip_stride <= 0:
            raise ValueError("clip_stride must be positive")
        if not 0.0 <= minimum_mask_fraction <= 1.0:
            raise ValueError("minimum_mask_fraction must be in [0,1]")
        if crop_sampling not in ("mask", "energy-stratified"):
            raise ValueError(
                "crop_sampling must be 'mask' or 'energy-stratified'"
            )
        if not 0.0 <= deployment_scale_probability <= 1.0:
            raise ValueError("deployment_scale_probability must be in [0,1]")
        if deployment_scale_factor < 1:
            raise ValueError("deployment_scale_factor must be at least one")
        if deployment_scale_probability > 0.0 and crop_size is None:
            raise ValueError(
                "deployment-scale sampling requires a finite output crop_size"
            )
        crop_probabilities = np.asarray(
            (
                mask_crop_probability,
                high_energy_crop_probability,
                high_chroma_crop_probability,
                dark_crop_probability,
            ),
            dtype=np.float64,
        )
        if np.any(crop_probabilities < 0.0) or crop_probabilities.sum() <= 0.0:
            raise ValueError(
                "Crop sampling probabilities must be non-negative and sum above zero"
            )

        if isinstance(sequence_directories, (str, Path)):
            directories = discover_sequence_directories(sequence_directories)
        else:
            directories = [Path(path) for path in sequence_directories]
        if not directories:
            raise ValueError("No SSR sequence directories were found")

        self.clips: list[_SequenceClip] = []
        for sequence_directory in directories:
            frames = _load_sequence_frame_directories(sequence_directory)
            selected_length = len(frames) if clip_length is None else clip_length
            if len(frames) < selected_length:
                continue
            for start in range(0, len(frames) - selected_length + 1, clip_stride):
                self.clips.append(
                    _SequenceClip(
                        sequence_directory=sequence_directory,
                        frame_directories=frames[start : start + selected_length],
                        start_frame=start,
                    )
                )
        if not self.clips:
            raise ValueError(
                "No sequence is long enough for the requested clip length "
                f"{clip_length}"
            )

        self.crop_size = crop_size
        self.apply_reinhard = apply_reinhard
        self.minimum_mask_fraction = minimum_mask_fraction
        self.crop_attempts = crop_attempts
        self.crop_sampling = crop_sampling
        self.crop_sampling_probabilities = (
            crop_probabilities / crop_probabilities.sum()
        )
        self.deployment_scale_probability = float(deployment_scale_probability)
        self.deployment_scale_factor = int(deployment_scale_factor)
        self.seed = seed
        self.random_crop_each_access = random_crop_each_access
        self._main_process_rng = np.random.default_rng(seed)
        self._worker_rngs: dict[int, np.random.Generator] = {}

    def _rng(self) -> np.random.Generator:
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            return self._main_process_rng
        if worker_info.id not in self._worker_rngs:
            self._worker_rngs[worker_info.id] = np.random.default_rng(
                worker_info.seed
            )
        return self._worker_rngs[worker_info.id]

    def get_main_rng_state(self) -> dict[str, Any]:
        """Return the main-process crop RNG state for checkpointing."""

        return self._main_process_rng.bit_generator.state

    def set_main_rng_state(self, state: dict[str, Any]) -> None:
        """Restore the main-process crop RNG state from a checkpoint."""

        self._main_process_rng.bit_generator.state = state

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> dict[str, Any]:
        clip = self.clips[index]
        rng = (
            self._rng()
            if self.random_crop_each_access
            else np.random.default_rng(
                np.random.SeedSequence((self.seed or 0, index))
            )
        )
        crop_sampling_category = "mask"
        if self.crop_sampling == "energy-stratified":
            crop_sampling_category = str(
                rng.choice(
                    ("mask", "high_energy", "high_chroma", "dark"),
                    p=self.crop_sampling_probabilities,
                )
            )
        deployment_scaled = (
            self.deployment_scale_probability > 0.0
            and self.deployment_scale_factor > 1
            and bool(rng.random() < self.deployment_scale_probability)
        )
        source_crop_size = self.crop_size
        if deployment_scaled:
            if isinstance(self.crop_size, int):
                source_crop_size = self.crop_size * self.deployment_scale_factor
            else:
                assert self.crop_size is not None
                source_crop_size = (
                    int(self.crop_size[0]) * self.deployment_scale_factor,
                    int(self.crop_size[1]) * self.deployment_scale_factor,
                )
        sequence = load_training_sequence(
            clip.frame_directories,
            sequence_directory=clip.sequence_directory,
            crop_size=source_crop_size,
            apply_reinhard=self.apply_reinhard,
            minimum_mask_fraction=self.minimum_mask_fraction,
            crop_attempts=self.crop_attempts,
            crop_sampling_category=crop_sampling_category,
            rng=rng,
        )
        sample = {
            "current": torch.from_numpy(sequence.current),
            "target": torch.from_numpy(sequence.target),
            "mask": torch.from_numpy(sequence.mask),
            "glossy_grid": torch.from_numpy(sequence.glossy_grid),
            "geometry_grid": torch.from_numpy(sequence.geometry_grid),
            "glossy_valid": torch.from_numpy(sequence.glossy_valid),
            "geometry_valid": torch.from_numpy(sequence.geometry_valid),
            "sequence_directory": str(sequence.sequence_directory),
            "frame_directories": [
                str(path) for path in sequence.frame_directories
            ],
            "start_frame": clip.start_frame,
            "crop_origin": sequence.crop_origin,
            "crop_sampling_category": sequence.crop_sampling_category,
        }
        if self.crop_size is not None:
            sample = resize_sequence_sample_for_deployment(sample, self.crop_size)
        return sample


def build_recurrent_input(
    current: Any,
    previous_prediction: Any,
    glossy_grid: Any,
    geometry_grid: Any,
    glossy_valid: Any,
    geometry_valid: Any,
) -> Any:
    """Build one 15-channel recurrent input from a previous prediction.

    Tensors are expected to include a batch dimension. Sampling uses zero
    padding and ``align_corners=False``, matching the crop-local grid
    conversion performed by :class:`SsrSequenceDataset`.
    """

    if torch is None:
        raise RuntimeError("PyTorch is required to build recurrent inputs")
    import torch.nn.functional as functional

    if current.ndim != 4 or current.shape[1] != len(CURRENT_FEATURE_CHANNEL_NAMES):
        raise ValueError(
            f"Expected current [B,{len(CURRENT_FEATURE_CHANNEL_NAMES)},H,W], "
            f"got {tuple(current.shape)}"
        )
    if previous_prediction.ndim != 4 or previous_prediction.shape[1] != 3:
        raise ValueError(
            "Expected previous_prediction [B,3,H,W], "
            f"got {tuple(previous_prediction.shape)}"
        )
    glossy_history = functional.grid_sample(
        previous_prediction,
        glossy_grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ) * glossy_valid
    geometry_history = functional.grid_sample(
        previous_prediction,
        geometry_grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ) * geometry_valid
    return torch.cat((current, glossy_history, geometry_history), dim=1)


def resize_sequence_sample_for_deployment(
    sample: dict[str, Any],
    output_size: int | tuple[int, int],
) -> dict[str, Any]:
    """Downsample a recurrent crop with the runtime's feature contract.

    MoerEngine center-samples current features and reprojection fields when a
    fixed-resolution network is smaller than the render target.  Supervised
    radiance uses area filtering so the low-resolution target represents the
    footprint reconstructed by the upscaled prediction.  Masks remain binary.
    """

    if torch is None:
        raise RuntimeError("PyTorch is required to resize sequence samples")
    import torch.nn.functional as functional

    if isinstance(output_size, int):
        selected_output_size = (output_size, output_size)
    else:
        selected_output_size = (int(output_size[0]), int(output_size[1]))
    if selected_output_size[0] <= 0 or selected_output_size[1] <= 0:
        raise ValueError(f"Output size must be positive, got {selected_output_size}")

    source_size = tuple(int(value) for value in sample["current"].shape[-2:])
    if source_size[0] < selected_output_size[0] or source_size[1] < selected_output_size[1]:
        raise ValueError(
            f"Deployment resize cannot enlarge {source_size} to {selected_output_size}"
        )
    if source_size == selected_output_size:
        result = dict(sample)
    else:
        result = dict(sample)
        result["current"] = functional.interpolate(
            sample["current"],
            size=selected_output_size,
            mode="nearest",
        ).contiguous()
        result["target"] = functional.interpolate(
            sample["target"],
            size=selected_output_size,
            mode="area",
        ).contiguous()
        result["mask"] = functional.interpolate(
            sample["mask"],
            size=selected_output_size,
            mode="nearest",
        ).contiguous()
        for prefix in ("glossy", "geometry"):
            valid = functional.interpolate(
                sample[f"{prefix}_valid"],
                size=selected_output_size,
                mode="nearest",
            ).contiguous()
            grid = functional.interpolate(
                sample[f"{prefix}_grid"].movedim(-1, 1),
                size=selected_output_size,
                mode="nearest",
            ).movedim(1, -1).contiguous()
            grid = torch.where(
                valid.movedim(1, -1) > 0.5,
                grid,
                torch.full_like(grid, 2.0),
            )
            result[f"{prefix}_grid"] = grid
            result[f"{prefix}_valid"] = valid

    scale_y = source_size[0] / selected_output_size[0]
    scale_x = source_size[1] / selected_output_size[1]
    result["source_crop_size"] = source_size
    result["output_crop_size"] = selected_output_size
    result["deployment_scale_factor"] = float(min(scale_y, scale_x))
    result["deployment_scaled"] = bool(source_size != selected_output_size)
    return result
