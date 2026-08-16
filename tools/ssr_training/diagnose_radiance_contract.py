"""Diagnose whether neural SSR energy loss comes from coverage or radiance.

This utility intentionally reads exported float16 tensors directly. It does not
modify the capture and does not require PyTorch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _frame_directories(path: Path) -> list[Path]:
    if (path / "metadata.json").is_file():
        return [path]
    manifest_path = path / "sequence.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Expected metadata.json or sequence.json below {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [path / entry["directory"] for entry in manifest["frames"]]


def _load_tensor(frame: Path, metadata: dict, name: str) -> np.ndarray:
    entry = next(item for item in metadata["tensors"] if item["name"] == name)
    expected = int(metadata["width"]) * int(metadata["height"]) * 4
    tensor = np.fromfile(frame / entry["file"], dtype="<f2")
    if tensor.size != expected:
        raise ValueError(
            f"{frame / entry['file']} contains {tensor.size} values; expected {expected}"
        )
    return tensor.reshape(int(metadata["height"]), int(metadata["width"]), 4).astype(np.float32)


def _reinhard(value: np.ndarray) -> np.ndarray:
    value = np.maximum(value, 0.0)
    return value / (1.0 + value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path, help="Exported frame or sequence directory")
    arguments = parser.parse_args()

    rows: list[dict[str, float]] = []
    diagnostic_flags: list[bool] = []
    for frame in _frame_directories(arguments.capture.resolve()):
        metadata = json.loads((frame / "metadata.json").read_text(encoding="utf-8"))
        ssr = _load_tensor(frame, metadata, "ssr_radiance")
        gt = _load_tensor(frame, metadata, "ssr_ground_truth")
        if not np.isfinite(ssr).all() or not np.isfinite(gt).all():
            raise ValueError(f"{frame} contains NaN or Inf")

        reflection_mask = gt[..., 3] > 0.5
        hit_mask = ssr[..., 3] > 0.5
        valid_hits = reflection_mask & hit_mask
        if not reflection_mask.any():
            raise ValueError(f"{frame} contains no reflective target pixels")

        ssr_ldr = _reinhard(ssr[..., :3])
        gt_ldr = _reinhard(gt[..., :3])
        ssr_mean = float(ssr_ldr[reflection_mask].mean())
        gt_mean = float(gt_ldr[reflection_mask].mean())
        ssr_hit_mean = float(ssr_ldr[valid_hits].mean()) if valid_hits.any() else 0.0
        gt_hit_mean = float(gt_ldr[valid_hits].mean()) if valid_hits.any() else 0.0

        difference = np.abs(ssr[..., :3][valid_hits] - gt[..., :3][valid_hits])
        denominator = np.maximum(np.abs(gt[..., :3][valid_hits]), 1e-3)
        rows.append(
            {
                "mask": float(reflection_mask.mean()),
                "hit": float(hit_mask[reflection_mask].mean()),
                "ssr": ssr_mean,
                "gt": gt_mean,
                "all_ratio": ssr_mean / max(gt_mean, 1e-9),
                "ssr_hit": ssr_hit_mean,
                "gt_hit": gt_hit_mean,
                "hit_ratio": ssr_hit_mean / max(gt_hit_mean, 1e-9),
                "constant_abs_p99": float(np.percentile(difference, 99)) if difference.size else np.inf,
                "constant_rel_p99": float(np.percentile(difference / denominator, 99))
                if difference.size
                else np.inf,
            }
        )
        diagnostic_flags.append(bool(metadata.get("diagnostic_constant_incident_radiance", False)))

    names = ("mask", "hit", "ssr", "gt", "all_ratio", "ssr_hit", "gt_hit", "hit_ratio")
    mean = {name: float(np.mean([row[name] for row in rows])) for name in names}
    print(f"Frames: {len(rows)}")
    print(f"Reflection-mask coverage: {mean['mask']:.4f}")
    print(f"SSR hit rate inside mask: {mean['hit']:.4f}")
    print(f"Masked Reinhard mean: SSR={mean['ssr']:.6f}, GT={mean['gt']:.6f}, ratio={mean['all_ratio']:.4f}")
    print(
        "Hit-conditioned Reinhard mean: "
        f"SSR={mean['ssr_hit']:.6f}, GT={mean['gt_hit']:.6f}, ratio={mean['hit_ratio']:.4f}"
    )
    print(
        "Interpretation: hit rate measures screen-space coverage loss; "
        "hit-conditioned ratio measures radiance mismatch after a hit."
    )

    if all(diagnostic_flags):
        abs_p99 = max(row["constant_abs_p99"] for row in rows)
        rel_p99 = max(row["constant_rel_p99"] for row in rows)
        passed = abs_p99 <= 0.005 and rel_p99 <= 0.05
        print(f"Constant-white primary-weight abs p99: {abs_p99:.6f}")
        print(f"Constant-white primary-weight rel p99: {rel_p99:.4f}")
        print(f"PRIMARY WEIGHT TEST: {'PASS' if passed else 'FAIL'}")
    elif any(diagnostic_flags):
        print("WARNING: diagnostic and production frames are mixed in this sequence.")


if __name__ == "__main__":
    main()
