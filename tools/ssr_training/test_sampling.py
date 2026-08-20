"""Small deterministic tests for neural SSR training sampling."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    from .dataset import _choose_sequence_crop_origin
    from .train_teacher import (
        _scene_balanced_sample_weights,
        _scene_path_balanced_sample_weights,
        _sequence_group_name,
        _sequence_path_name,
    )
except ImportError:
    from dataset import _choose_sequence_crop_origin  # type: ignore[no-redef]
    from train_teacher import (  # type: ignore[no-redef]
        _scene_balanced_sample_weights,
        _scene_path_balanced_sample_weights,
        _sequence_group_name,
        _sequence_path_name,
    )


class CropSamplingTests(unittest.TestCase):
    def test_energy_categories_select_different_target_regions(self) -> None:
        ground_truth = np.zeros((16, 32, 4), dtype=np.float32)
        ground_truth[..., 3] = 1.0
        ground_truth[:, :16, :3] = 0.01
        ground_truth[:, 16:, :3] = 10.0
        masks = [ground_truth[..., 3]]

        dark_origin = _choose_sequence_crop_origin(
            [ground_truth],
            masks,
            [True],
            (16, 32),
            (8, 8),
            np.random.default_rng(7),
            0.01,
            128,
            "dark",
        )
        bright_origin = _choose_sequence_crop_origin(
            [ground_truth],
            masks,
            [True],
            (16, 32),
            (8, 8),
            np.random.default_rng(7),
            0.01,
            128,
            "high_energy",
        )

        self.assertLess(dark_origin[1], 16)
        self.assertGreaterEqual(bright_origin[1], 16)


class SceneBalancedSamplingTests(unittest.TestCase):
    def test_inverse_clip_counts_equalize_group_probability(self) -> None:
        root = Path("dataset")
        clips = [
            SimpleNamespace(sequence_directory=root / "sponza" / "a"),
            SimpleNamespace(sequence_directory=root / "sponza" / "b"),
            SimpleNamespace(sequence_directory=root / "square" / "a"),
        ]
        dataset = SimpleNamespace(clips=clips)
        groups = {
            str((root / "sponza" / "a").resolve()): "sponza",
            str((root / "sponza" / "b").resolve()): "sponza",
            str((root / "square" / "a").resolve()): "square",
        }

        weights, counts = _scene_balanced_sample_weights(dataset, groups)

        self.assertEqual(counts, {"sponza": 2, "square": 1})
        self.assertAlmostEqual(float(weights[:2].sum()), float(weights[2]))

    def test_group_is_first_directory_below_root(self) -> None:
        root = Path("dataset").resolve()
        sequence = root / "bistro_ex" / "path2" / "sequence_1"
        self.assertEqual(_sequence_group_name(sequence, root), "bistro_ex")

    def test_hierarchical_weights_equalize_scenes_and_paths(self) -> None:
        root = Path("dataset")
        sequence_directories = [
            root / "sponza" / "path1" / "sequence_1",
            root / "sponza" / "path1" / "sequence_2",
            root / "sponza" / "path2" / "sequence_3",
            root / "square" / "path1" / "sequence_4",
        ]
        dataset = SimpleNamespace(
            clips=[
                SimpleNamespace(sequence_directory=sequence)
                for sequence in sequence_directories
            ]
        )
        scenes = {
            str(sequence.resolve()): _sequence_group_name(sequence, root)
            for sequence in sequence_directories
        }
        paths = {
            str(sequence.resolve()): _sequence_path_name(sequence, root)
            for sequence in sequence_directories
        }

        weights, scene_counts, path_counts = _scene_path_balanced_sample_weights(
            dataset,
            scenes,
            paths,
        )

        self.assertEqual(scene_counts, {"sponza": 3, "square": 1})
        self.assertEqual(
            path_counts,
            {"sponza/path1": 2, "sponza/path2": 1, "square/path1": 1},
        )
        self.assertAlmostEqual(float(weights[0] + weights[1]), float(weights[2]))
        self.assertAlmostEqual(float(weights[:3].sum()), float(weights[3]))

    def test_path_is_second_directory_below_root(self) -> None:
        root = Path("dataset").resolve()
        sequence = root / "square" / "path5" / "sequence_1"
        self.assertEqual(_sequence_path_name(sequence, root), "square/path5")


if __name__ == "__main__":
    unittest.main()
