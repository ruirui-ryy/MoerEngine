"""Small deterministic tests for neural SSR evaluation buckets."""

from __future__ import annotations

import unittest

import torch

try:
    from .evaluate_teacher import (
        _frame_position_bucket,
        _frame_hue_metrics,
        _hierarchy_key,
        _target_luminance_bucket,
    )
except ImportError:
    from evaluate_teacher import (  # type: ignore[no-redef]
        _frame_position_bucket,
        _frame_hue_metrics,
        _hierarchy_key,
        _target_luminance_bucket,
    )


class EvaluationBucketTests(unittest.TestCase):
    def test_hue_metrics_distinguish_correct_and_uniform_wrong_hues(self) -> None:
        target = torch.zeros((1, 3, 1, 2))
        target[0, 0, 0, 0] = 1.0
        target[0, 2, 0, 1] = 1.0
        uniform = torch.zeros_like(target)
        uniform[:, 0] = 1.0
        mask = torch.ones((1, 1, 2))

        correct = _frame_hue_metrics(target, target, target, mask)
        collapsed = _frame_hue_metrics(uniform, target, uniform, mask)

        self.assertAlmostEqual(
            correct["prediction_target_hue_cosine"][0],
            1.0,
            places=6,
        )
        self.assertLess(collapsed["prediction_target_hue_cosine"][0], 0.6)
        self.assertGreater(collapsed["prediction_hue_concentration"][0], 0.99)
        self.assertLess(correct["target_hue_concentration"][0], 0.5)

    def test_ten_frame_positions_match_training_diagnostics(self) -> None:
        buckets = [_frame_position_bucket(index, 10) for index in range(10)]
        self.assertEqual(buckets[0], "initial")
        self.assertEqual(buckets[1:8], ["middle"] * 7)
        self.assertEqual(buckets[8:], ["late"] * 2)

    def test_luminance_thresholds_are_half_open(self) -> None:
        self.assertEqual(_target_luminance_bucket(0.049, 0.05, 0.20), "dark")
        self.assertEqual(_target_luminance_bucket(0.05, 0.05, 0.20), "medium")
        self.assertEqual(_target_luminance_bucket(0.20, 0.05, 0.20), "bright")

    def test_scene_and_path_keys_ignore_sequence_directory(self) -> None:
        sequence = "square/test2/sequence_123"
        self.assertEqual(_hierarchy_key(sequence, 1), "square")
        self.assertEqual(_hierarchy_key(sequence, 2), "square/test2")


if __name__ == "__main__":
    unittest.main()
