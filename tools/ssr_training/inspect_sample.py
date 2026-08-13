"""Inspect one exported MoerEngine SSR training frame.

Example:

    python tools/ssr_training/inspect_sample.py \
        target/bin/Debug/saved/ssr_dataset/frame_015593

The script prints channel statistics and writes PNG previews plus a JSON report
to <frame_directory>/inspection by default.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

try:
    from .dataset import (
        INPUT_CHANNEL_NAMES,
        TARGET_CHANNEL_NAMES,
        SsrTrainingSample,
        load_training_sample,
    )
except ImportError:
    from dataset import (  # type: ignore[no-redef]
        INPUT_CHANNEL_NAMES,
        TARGET_CHANNEL_NAMES,
        SsrTrainingSample,
        load_training_sample,
    )


def _channel_statistics(value: np.ndarray) -> dict[str, float | int]:
    finite = np.isfinite(value)
    finite_value = value[finite]
    if finite_value.size == 0:
        return {
            "minimum": 0.0,
            "maximum": 0.0,
            "mean": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p99": 0.0,
            "nonzero": 0,
            "nan": int(np.isnan(value).sum()),
            "inf": int(np.isinf(value).sum()),
        }
    percentiles = np.percentile(finite_value, (50.0, 90.0, 99.0))
    return {
        "minimum": float(finite_value.min()),
        "maximum": float(finite_value.max()),
        "mean": float(finite_value.mean()),
        "p50": float(percentiles[0]),
        "p90": float(percentiles[1]),
        "p99": float(percentiles[2]),
        "nonzero": int(np.count_nonzero(finite_value)),
        "nan": int(np.isnan(value).sum()),
        "inf": int(np.isinf(value).sum()),
    }


def _to_u8(value: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(value, 0.0, 1.0) * 255.0).astype(np.uint8)


def _rgb_image(chw: np.ndarray) -> Image.Image:
    return Image.fromarray(_to_u8(chw[:3].transpose(1, 2, 0)), mode="RGB")


def _scalar_image(hw: np.ndarray, scale: float = 1.0) -> Image.Image:
    gray = _to_u8(hw * scale)
    return Image.fromarray(np.repeat(gray[..., None], 3, axis=2), mode="RGB")


def _lobe_radii_image(sample: SsrTrainingSample) -> Image.Image:
    major = np.clip(sample.input[3] * 0.5, 0.0, 1.0)
    minor = np.clip(sample.input[4] * 0.5, 0.0, 1.0)
    rgb = np.stack((major, minor, np.zeros_like(major)), axis=-1)
    return Image.fromarray(_to_u8(rgb), mode="RGB")


def _lobe_direction_image(sample: SsrTrainingSample) -> Image.Image:
    direction_x = np.clip(sample.input[5] * 0.5 + 0.5, 0.0, 1.0)
    direction_y = np.clip(sample.input[6] * 0.5 + 0.5, 0.0, 1.0)
    rgb = np.stack(
        (direction_x, direction_y, np.full_like(direction_x, 0.5)),
        axis=-1,
    )
    return Image.fromarray(_to_u8(rgb), mode="RGB")


def _add_title(image: Image.Image, title: str, title_height: int = 28) -> Image.Image:
    titled = Image.new("RGB", (image.width, image.height + title_height), "white")
    titled.paste(image, (0, title_height))
    draw = ImageDraw.Draw(titled)
    draw.text((8, 7), title, fill="black")
    return titled


def _thumbnail(image: Image.Image, width: int = 480, height: int = 270) -> Image.Image:
    result = image.copy()
    result.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), "black")
    canvas.paste(
        result,
        ((width - result.width) // 2, (height - result.height) // 2),
    )
    return canvas


def _make_overview(entries: list[tuple[str, Image.Image]]) -> Image.Image:
    columns = 3
    tile_width = 480
    image_height = 270
    title_height = 28
    rows = (len(entries) + columns - 1) // columns
    overview = Image.new(
        "RGB",
        (columns * tile_width, rows * (image_height + title_height)),
        "white",
    )
    for index, (title, image) in enumerate(entries):
        tile = _add_title(_thumbnail(image, tile_width, image_height), title)
        x = (index % columns) * tile_width
        y = (index // columns) * (image_height + title_height)
        overview.paste(tile, (x, y))
    return overview


def _write_previews(sample: SsrTrainingSample, output_directory: Path) -> list[Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    previews = {
        "noisy_ssr.png": _rgb_image(sample.input[0:3]),
        "ground_truth.png": _rgb_image(sample.target),
        "reflection_mask.png": _scalar_image(sample.mask[0]),
        "lobe_radii.png": _lobe_radii_image(sample),
        "lobe_direction.png": _lobe_direction_image(sample),
        "edge_factor.png": _scalar_image(sample.input[7], scale=0.5),
        "hit_distance.png": _scalar_image(sample.input[8]),
        "history_glossy.png": _rgb_image(sample.input[9:12]),
        "history_geometry.png": _rgb_image(sample.input[12:15]),
    }

    written_paths: list[Path] = []
    for filename, image in previews.items():
        path = output_directory / filename
        image.save(path)
        written_paths.append(path)

    overview_entries = [
        ("Noisy SSR - Reinhard", previews["noisy_ssr.png"]),
        ("Ground Truth - Reinhard", previews["ground_truth.png"]),
        ("Reflection Mask", previews["reflection_mask.png"]),
        ("Lobe Radii: R=major, G=minor", previews["lobe_radii.png"]),
        ("Lobe Direction: R=x, G=y", previews["lobe_direction.png"]),
        ("Edge Factor / 2", previews["edge_factor.png"]),
        ("Normalized Hit Distance", previews["hit_distance.png"]),
        ("Glossy History - Reinhard", previews["history_glossy.png"]),
        ("Geometry History - Reinhard", previews["history_geometry.png"]),
    ]
    overview_path = output_directory / "overview.png"
    _make_overview(overview_entries).save(overview_path)
    written_paths.append(overview_path)
    return written_paths


def _build_report(sample: SsrTrainingSample) -> dict[str, Any]:
    input_stats = {
        name: _channel_statistics(sample.input[index])
        for index, name in enumerate(INPUT_CHANNEL_NAMES)
    }
    target_stats = {
        name: _channel_statistics(sample.target[index])
        for index, name in enumerate(TARGET_CHANNEL_NAMES)
    }
    mask = sample.mask[0] > 0.5
    masked_noisy = sample.input[:3].transpose(1, 2, 0)[mask]
    masked_target = sample.target.transpose(1, 2, 0)[mask]
    unmasked_target = sample.target.transpose(1, 2, 0)[~mask]
    masked_noisy_mean = float(masked_noisy.mean()) if masked_noisy.size else 0.0
    masked_target_mean = float(masked_target.mean()) if masked_target.size else 0.0
    return {
        "frame_directory": str(sample.frame_directory.resolve()),
        "input_shape": list(sample.input.shape),
        "target_shape": list(sample.target.shape),
        "mask_shape": list(sample.mask.shape),
        "reinhard_applied": True,
        "history_source": sample.metadata.get("history_source", "unknown"),
        "ssr_radiance_contract": sample.metadata.get(
            "ssr_radiance_contract", "legacy_unweighted_hit_radiance"
        ),
        "ssr_traversal": sample.metadata.get("ssr_traversal", "legacy_unspecified"),
        "ground_truth_generator": sample.metadata.get(
            "ground_truth_generator", "unknown"
        ),
        "ground_truth_paper_equivalent": bool(
            sample.metadata.get("ground_truth_paper_equivalent", False)
        ),
        "mask_pixels": int(mask.sum()),
        "mask_ratio": float(mask.mean()),
        "masked_target_nonzero": int(np.count_nonzero(masked_target)),
        "unmasked_target_nonzero": int(np.count_nonzero(unmasked_target)),
        "masked_noisy_mean": masked_noisy_mean,
        "masked_target_mean": masked_target_mean,
        "masked_noisy_to_target_mean_ratio": (
            masked_noisy_mean / masked_target_mean
            if masked_target_mean > 1e-8
            else None
        ),
        "input_channels": input_stats,
        "target_channels": target_stats,
        "mask": _channel_statistics(sample.mask[0]),
    }


def _print_report(report: dict[str, Any]) -> None:
    print(f"Frame: {report['frame_directory']}")
    print(
        "Shapes: "
        f"input={report['input_shape']} "
        f"target={report['target_shape']} "
        f"mask={report['mask_shape']}"
    )
    print(
        f"Reflection mask: {report['mask_pixels']} pixels "
        f"({report['mask_ratio'] * 100.0:.2f}%)"
    )
    print(f"History source: {report['history_source']}")
    print(f"SSR radiance contract: {report['ssr_radiance_contract']}")
    print(f"SSR traversal: {report['ssr_traversal']}")
    print(
        "GT: "
        f"{report['ground_truth_generator']}, "
        f"paper equivalent={report['ground_truth_paper_equivalent']}"
    )
    print()
    print(
        f"{'channel':32} {'min':>10} {'max':>10} {'mean':>10} "
        f"{'p99':>10} {'nonzero':>12}"
    )
    print("-" * 90)
    for group in ("input_channels", "target_channels"):
        for name, stats in report[group].items():
            print(
                f"{name:32} "
                f"{stats['minimum']:10.5f} "
                f"{stats['maximum']:10.5f} "
                f"{stats['mean']:10.5f} "
                f"{stats['p99']:10.5f} "
                f"{stats['nonzero']:12d}"
            )
    mask_stats = report["mask"]
    print(
        f"{'reflection_mask':32} "
        f"{mask_stats['minimum']:10.5f} "
        f"{mask_stats['maximum']:10.5f} "
        f"{mask_stats['mean']:10.5f} "
        f"{mask_stats['p99']:10.5f} "
        f"{mask_stats['nonzero']:12d}"
    )
    print()
    print(
        "Target RGB outside reflection mask: "
        f"{report['unmasked_target_nonzero']} nonzero values"
    )
    ratio = report["masked_noisy_to_target_mean_ratio"]
    ratio_text = f"{ratio:.3f}x" if ratio is not None else "undefined"
    print(
        "Masked RGB mean: "
        f"noisy={report['masked_noisy_mean']:.6f}, "
        f"target={report['masked_target_mean']:.6f}, "
        f"ratio={ratio_text}"
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect one MoerEngine SSR training frame"
    )
    parser.add_argument(
        "frame_directory",
        type=Path,
        help="Exported frame directory containing metadata.json",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=None,
        help="Preview output directory (default: <frame>/inspection)",
    )
    parser.add_argument(
        "--no-reinhard",
        action="store_true",
        help="Inspect raw HDR colors instead of network-ready Reinhard values",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    output_directory = (
        arguments.output_directory
        if arguments.output_directory is not None
        else arguments.frame_directory / "inspection"
    )
    sample = load_training_sample(
        arguments.frame_directory,
        apply_reinhard=not arguments.no_reinhard,
    )
    report = _build_report(sample)
    report["reinhard_applied"] = not arguments.no_reinhard
    _print_report(report)

    written_paths = _write_previews(sample, output_directory)
    report_path = output_directory / "inspection_stats.json"
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    written_paths.append(report_path)

    print()
    print(f"Wrote {len(written_paths)} inspection files to {output_directory.resolve()}")


if __name__ == "__main__":
    main()
