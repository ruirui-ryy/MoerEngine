"""Unit tests for controlled neural SSR history interventions."""

from __future__ import annotations

import unittest

import torch
from torch import nn

try:
    from .diagnose_teacher_color import frame_color_metrics, unroll_history_mode
except ImportError:
    from diagnose_teacher_color import (  # type: ignore[no-redef]
        frame_color_metrics,
        unroll_history_mode,
    )


class _HistoryAverage(nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return (value[:, 0:3] + value[:, 9:12] + value[:, 12:15]) / 3.0


def _identity_grid(frame_count: int, size: int = 2) -> torch.Tensor:
    coordinates = torch.linspace(-0.5, 0.5, size)
    y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
    grid = torch.stack((x, y), dim=-1)
    return grid.view(1, 1, size, size, 2).expand(1, frame_count, -1, -1, -1).clone()


class ColorDiagnosticTests(unittest.TestCase):
    def setUp(self) -> None:
        frame_count = 3
        current = torch.zeros(1, frame_count, 9, 2, 2)
        current[:, :, 0:3] = 0.6
        valid = torch.ones(1, frame_count, 1, 2, 2)
        valid[:, 0] = 0.0
        self.sample = {
            "current": current,
            "target": current[:, :, 0:3].clone(),
            "mask": torch.ones(1, frame_count, 1, 2, 2),
            "glossy_grid": _identity_grid(frame_count),
            "geometry_grid": _identity_grid(frame_count),
            "glossy_valid": valid,
            "geometry_valid": valid.clone(),
        }

    def test_zero_all_really_clears_both_history_triplets(self) -> None:
        _, inputs = unroll_history_mode(_HistoryAverage(), self.sample, "zero_all")
        for value in inputs:
            self.assertEqual(torch.count_nonzero(value[:, 9:15]).item(), 0)

    def test_single_history_ablation_preserves_the_other_path(self) -> None:
        _, glossy_zero = unroll_history_mode(
            _HistoryAverage(), self.sample, "zero_glossy"
        )
        _, geometry_zero = unroll_history_mode(
            _HistoryAverage(), self.sample, "zero_geometry"
        )
        self.assertEqual(torch.count_nonzero(glossy_zero[1][:, 9:12]).item(), 0)
        self.assertGreater(torch.count_nonzero(glossy_zero[1][:, 12:15]).item(), 0)
        self.assertGreater(torch.count_nonzero(geometry_zero[1][:, 9:12]).item(), 0)
        self.assertEqual(torch.count_nonzero(geometry_zero[1][:, 12:15]).item(), 0)

    def test_color_metrics_report_perfect_prediction(self) -> None:
        red = torch.zeros(1, 3, 2, 2)
        red[:, 0] = 0.5
        mask = torch.ones(1, 1, 2, 2)
        metrics = frame_color_metrics(red, red, red, red, red, mask, mask, mask)
        self.assertAlmostEqual(float(metrics["prediction_target_l1"]), 0.0)
        self.assertAlmostEqual(float(metrics["luminance_retention"]), 1.0)
        self.assertAlmostEqual(float(metrics["chroma_retention"]), 1.0)
        self.assertAlmostEqual(
            float(metrics["prediction_target_hue_cosine"]), 1.0, places=6
        )


if __name__ == "__main__":
    unittest.main()
