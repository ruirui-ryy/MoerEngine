"""Quantify SSR/GT radiance loss using diagnostic decomposition exports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _frames(path: Path) -> list[Path]:
    if (path / "metadata.json").is_file():
        return [path]
    manifest_path = path / "sequence.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Expected metadata.json or sequence.json below {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [path / str(entry["directory"]) for entry in manifest["frames"]]


def _load(frame: Path, metadata: dict, name: str) -> np.ndarray:
    entry = next(item for item in metadata["tensors"] if item["name"] == name)
    dtype_name = entry.get("dtype", metadata.get("dtype", "float16"))
    dtype = {"float16": "<f2", "float32": "<f4"}.get(dtype_name)
    if dtype is None:
        raise ValueError(f"Unsupported dtype {dtype_name!r} for {name}")
    height, width = int(metadata["height"]), int(metadata["width"])
    tensor = np.fromfile(frame / entry["file"], dtype=dtype)
    channel_count = len(entry["channels"])
    expected = height * width * channel_count
    if tensor.size != expected:
        raise ValueError(f"{frame / entry['file']} has {tensor.size} values; expected {expected}")
    return tensor.reshape(height, width, channel_count).astype(np.float32)


def _sample_bilinear(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    x = np.clip(uv[:, 0] * width - 0.5, 0.0, width - 1.0)
    y = np.clip(uv[:, 1] * height - 0.5, 0.0, height - 1.0)
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    tx, ty = (x - x0)[:, None], (y - y0)[:, None]
    top = image[y0, x0, :3] * (1.0 - tx) + image[y0, x1, :3] * tx
    bottom = image[y1, x0, :3] * (1.0 - tx) + image[y1, x1, :3] * tx
    return top * (1.0 - ty) + bottom * ty


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / max(denominator, 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    arguments = parser.parse_args()

    sums = {name: 0.0 for name in (
        "mask_pixels", "hit_pixels", "ssr", "gt", "gt_env", "gt_geom",
        "gt_on_miss", "incident", "shadowed", "unshadowed",
        "camera_view_supported_direct", "ray_view_unshadowed", "ray_view_rt_visible",
        "environment_paths", "environment_trials",
        "closure_numerator", "closure_denominator",
        "primary_rt_hits", "primary_rt_trials",
        "long_term_ssr", "long_term_gt", "long_term_mask_pixels",
        "long_term_hit_probability",
    )}
    weight_abs_p99: list[float] = []
    weight_rel_p99: list[float] = []
    primary_rt_distance_ratios: list[np.ndarray] = []
    screen_hit_alignment_errors: list[np.ndarray] = []
    screen_hit_forward: list[np.ndarray] = []
    has_primary_rt_diagnostic = False
    has_screen_hit_alignment = False
    primary_rt_uses_exact_ssr_origin = False
    has_long_term_accumulation = False

    frame_directories = _frames(arguments.capture.resolve())
    for frame in frame_directories:
        metadata = json.loads((frame / "metadata.json").read_text(encoding="utf-8"))
        if not metadata.get("diagnostic_radiance_decomposition", False):
            raise ValueError(f"{frame} is not a radiance-decomposition capture")
        contract = metadata.get("radiance_decomposition_contract")
        if contract not in {
            "ssr_radiance_decomposition_v2",
            "ssr_radiance_decomposition_v3",
            "ssr_radiance_decomposition_v4",
        }:
            raise ValueError(
                f"{frame} uses the old radiance decomposition contract; "
                "re-export it with v2 or newer to obtain environment hit counts and "
                "same-hit RT visibility"
            )

        ssr = _load(frame, metadata, "ssr_radiance")
        hit_data = _load(frame, metadata, "ssr_hit_data")
        incident = _load(frame, metadata, "ssr_incident_radiance")
        weight = _load(frame, metadata, "ssr_primary_sample_weight")
        gt = _load(frame, metadata, "ssr_ground_truth")
        env_accumulation = _load(frame, metadata, "gt_environment_accumulation")
        shadowed = _load(frame, metadata, "raster_lighting_shadowed_pre_ao")
        unshadowed = _load(frame, metadata, "raster_lighting_unshadowed_pre_ao")
        hit_direct = _load(frame, metadata, "ssr_hit_direct_diagnostic")
        primary_rt = None
        if contract in {
            "ssr_radiance_decomposition_v3",
            "ssr_radiance_decomposition_v4",
        }:
            primary_rt = _load(frame, metadata, "ssr_primary_rt_diagnostic")
            has_primary_rt_diagnostic = True
            if contract == "ssr_radiance_decomposition_v4":
                has_screen_hit_alignment = True
                primary_rt_uses_exact_ssr_origin = True
        tensor_names = {entry["name"] for entry in metadata["tensors"]}
        long_term = None
        if "ssr_long_term_accumulation" in tensor_names:
            long_term = _load(frame, metadata, "ssr_long_term_accumulation")
            has_long_term_accumulation = True

        arrays = (
            ssr, hit_data, incident, weight, gt, env_accumulation,
            shadowed, unshadowed, hit_direct,
        )
        if not all(np.isfinite(array).all() for array in arrays):
            raise ValueError(f"{frame} contains NaN or Inf")
        if primary_rt is not None and not np.isfinite(primary_rt).all():
            raise ValueError(f"{frame} contains NaN or Inf in primary RT diagnostics")
        if long_term is not None and not np.isfinite(long_term).all():
            raise ValueError(f"{frame} contains NaN or Inf in long-term SSR accumulation")

        mask = gt[..., 3] > 0.5
        hits = mask & (ssr[..., 3] > 0.5)
        misses = mask & ~hits
        ground_truth_spp = max(int(metadata["ground_truth_spp"]), 1)
        gt_environment = env_accumulation[..., :3] / float(ground_truth_spp)
        gt_geometry = np.maximum(gt[..., :3] - gt_environment, 0.0)

        sums["mask_pixels"] += float(mask.sum())
        sums["hit_pixels"] += float(hits.sum())
        sums["ssr"] += float(np.maximum(ssr[..., :3][mask], 0.0).sum())
        sums["gt"] += float(np.maximum(gt[..., :3][mask], 0.0).sum())
        sums["gt_env"] += float(np.maximum(gt_environment[mask], 0.0).sum())
        sums["gt_geom"] += float(gt_geometry[mask].sum())
        sums["gt_on_miss"] += float(np.maximum(gt[..., :3][misses], 0.0).sum())
        sums["environment_paths"] += float(env_accumulation[..., 3][mask].sum())
        sums["environment_trials"] += float(mask.sum() * ground_truth_spp)
        if long_term is not None:
            sums["long_term_ssr"] += float(
                np.maximum(long_term[..., :3][mask], 0.0).sum()
            )
            sums["long_term_gt"] += float(np.maximum(gt[..., :3][mask], 0.0).sum())
            sums["long_term_mask_pixels"] += float(mask.sum())
            sums["long_term_hit_probability"] += float(long_term[..., 3][mask].sum())

        if hits.any():
            hit_uv = hit_data[..., :2][hits]
            sampled_shadowed = np.maximum(_sample_bilinear(shadowed, hit_uv), 0.0)
            sampled_unshadowed = np.maximum(_sample_bilinear(unshadowed, hit_uv), 0.0)
            luminance_weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
            sums["incident"] += float(
                (np.maximum(incident[..., :3][hits], 0.0) * luminance_weights).sum()
            )
            sums["shadowed"] += float((sampled_shadowed * luminance_weights).sum())
            sums["unshadowed"] += float((sampled_unshadowed * luminance_weights).sum())
            direct_valid = hits & (hit_direct[..., 3] > 0.5)
            sums["camera_view_supported_direct"] += float(
                hit_direct[..., 0][direct_valid].sum()
            )
            sums["ray_view_unshadowed"] += float(hit_direct[..., 1][direct_valid].sum())
            sums["ray_view_rt_visible"] += float(hit_direct[..., 2][direct_valid].sum())

            reconstructed = incident[..., :3][hits] * weight[..., :3][hits]
            reference = ssr[..., :3][hits]
            sums["closure_numerator"] += float(reconstructed.sum())
            sums["closure_denominator"] += float(reference.sum())
            difference = np.abs(reconstructed - reference)
            weight_abs_p99.append(float(np.percentile(difference, 99)))
            weight_rel_p99.append(float(np.percentile(
                difference / np.maximum(np.abs(reference), 1e-3), 99
            )))

            if primary_rt is not None:
                rt_hits = hits & (primary_rt[..., 0] > 0.5)
                sums["primary_rt_trials"] += float(hits.sum())
                sums["primary_rt_hits"] += float(rt_hits.sum())
                primary_rt_distance_ratios.append(primary_rt[..., 1][rt_hits])
                if contract == "ssr_radiance_decomposition_v4":
                    screen_hit_alignment_errors.append(primary_rt[..., 2][hits])
                    screen_hit_forward.append(primary_rt[..., 3][hits])

    print(f"Frames: {len(frame_directories)}")
    print(f"SSR hit rate inside reflection mask: {_ratio(sums['hit_pixels'], sums['mask_pixels']):.4f}")
    print(f"Linear energy SSR / GT: {_ratio(sums['ssr'], sums['gt']):.4f}")
    print(f"GT energy on SSR misses: {_ratio(sums['gt_on_miss'], sums['gt']):.4f}")
    print(f"GT environment contribution: {_ratio(sums['gt_env'], sums['gt']):.4f}")
    print(f"GT environment-path probability: {_ratio(sums['environment_paths'], sums['environment_trials']):.4f}")
    print(f"GT geometry/emissive contribution: {_ratio(sums['gt_geom'], sums['gt']):.4f}")
    print(
        "Hit incident retention after AO/optional bilateral: "
        f"{_ratio(sums['incident'], sums['shadowed']):.4f}"
    )
    print(
        "Hit Raster directional-shadow retention before AO: "
        f"{_ratio(sums['shadowed'], sums['unshadowed']):.4f}"
    )
    print(
        "Hit supported direct / Raster-all unshadowed luminance: "
        f"{_ratio(sums['camera_view_supported_direct'], sums['unshadowed']):.4f}"
    )
    print(
        "Hit ray-view / camera-view supported direct luminance: "
        f"{_ratio(sums['ray_view_unshadowed'], sums['camera_view_supported_direct']):.4f}"
    )
    print(
        "Hit ray-view RT-visible direct retention: "
        f"{_ratio(sums['ray_view_rt_visible'], sums['ray_view_unshadowed']):.4f}"
    )
    print(
        "SSR incident * primary weight energy closure: "
        f"{_ratio(sums['closure_numerator'], sums['closure_denominator']):.4f}"
    )
    if has_long_term_accumulation:
        print(
            "Long-term accumulated SSR / GT energy: "
            f"{_ratio(sums['long_term_ssr'], sums['long_term_gt']):.4f}"
        )
        print(
            "Long-term SSR mean hit probability inside reflection mask: "
            f"{_ratio(sums['long_term_hit_probability'], sums['long_term_mask_pixels']):.4f}"
        )
    else:
        print("Long-term accumulated SSR comparison: not exported")
    if has_primary_rt_diagnostic:
        ratios = np.concatenate(primary_rt_distance_ratios) if primary_rt_distance_ratios else np.empty(0)
        hit_rate = _ratio(sums["primary_rt_hits"], sums["primary_rt_trials"])
        origin_label = "exact-SSR-origin" if primary_rt_uses_exact_ssr_origin else "GT-origin"
        print(
            f"Same-direction {origin_label} RT hit rate among SSR hits: "
            f"{hit_rate:.6f} "
            f"({int(sums['primary_rt_hits'])} / {int(sums['primary_rt_trials'])})"
        )
        print(
            "RT/SSR hit-distance ratio median among RT hits: "
            f"{(float(np.median(ratios)) if ratios.size else 0.0):.4f}"
        )
        print(
            "Same-direction hit-distance agreement within 5% / 20%: "
            f"{(float(np.mean(np.abs(ratios - 1.0) <= 0.05)) if ratios.size else 0.0):.4f} / "
            f"{(float(np.mean(np.abs(ratios - 1.0) <= 0.20)) if ratios.size else 0.0):.4f}"
        )
        if has_screen_hit_alignment:
            alignment = np.concatenate(screen_hit_alignment_errors)
            forward = np.concatenate(screen_hit_forward)
            angle_degrees = np.degrees(np.arcsin(np.clip(alignment, 0.0, 1.0)))
            print(
                "SSR screen-hit ray-alignment angle median / p99 degrees: "
                f"{float(np.median(angle_degrees)):.4f} / "
                f"{float(np.percentile(angle_degrees, 99)):.4f}"
            )
            print(
                "SSR screen-hit alignment within 0.5 / 1 / 2 degrees: "
                f"{float(np.mean(angle_degrees <= 0.5)):.4f} / "
                f"{float(np.mean(angle_degrees <= 1.0)):.4f} / "
                f"{float(np.mean(angle_degrees <= 2.0)):.4f}"
            )
            print(f"SSR screen hits forward along ray: {float(np.mean(forward > 0.5)):.4f}")
    else:
        print("Same-direction primary RT agreement: unavailable in v2 capture")
    print(f"SSR incident * primary weight abs p99: {max(weight_abs_p99, default=0.0):.6f}")
    print(f"SSR incident * primary weight rel p99: {max(weight_rel_p99, default=0.0):.4f}")
    print(
        "GT geometry is derived as total GT minus the separately accumulated "
        "environment path contribution. Ratios use additive linear HDR RGB energy."
    )


if __name__ == "__main__":
    main()
