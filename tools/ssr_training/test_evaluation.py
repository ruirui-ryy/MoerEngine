"""Small deterministic tests for neural SSR evaluation buckets."""

from __future__ import annotations

import unittest

try:
    from .evaluate_teacher import (
        _frame_position_bucket,
        _hierarchy_key,
        _target_luminance_bucket,
    )
except ImportError:
    from evaluate_teacher import (  # type: ignore[no-redef]
        _frame_position_bucket,
        _hierarchy_key,
        _target_luminance_bucket,
    )


class EvaluationBucketTests(unittest.TestCase):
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
