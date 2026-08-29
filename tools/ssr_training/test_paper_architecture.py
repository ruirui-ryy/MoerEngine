"""Structural and compatibility tests for the paper-aligned SSR networks."""

from __future__ import annotations

import unittest

import torch
from torch import nn

from tools.ssr_training.model import (
    PaperAdditiveUpBlock,
    PaperSeparableConvBlock,
    checkpoint_architecture,
    checkpoint_normalization,
    create_student_unet,
    create_teacher_unet,
)
from tools.ssr_training.profile_model import convolution_macs


class PaperArchitectureTests(unittest.TestCase):
    def test_published_channel_scales_and_parameter_budgets(self) -> None:
        teacher = create_teacher_unet(64, architecture="paper")
        student = create_student_unet(8, architecture="paper")
        self.assertEqual(teacher.feature_channels, (64, 128, 256, 512, 1024))
        self.assertEqual(student.feature_channels, (8, 16, 32, 64, 128))
        self.assertLess(abs(teacher.parameter_count - 10_510_000) / 10_510_000, 0.08)
        self.assertLess(abs(student.parameter_count - 120_000) / 120_000, 0.08)

    def test_depthwise_average_pool_and_no_normalization_default(self) -> None:
        teacher = create_teacher_unet(64, architecture="paper")
        separable = next(
            module
            for module in teacher.modules()
            if isinstance(module, PaperSeparableConvBlock)
        )
        self.assertEqual(separable.depthwise.groups, separable.depthwise.in_channels)
        self.assertTrue(
            any(isinstance(module, nn.AvgPool2d) for module in teacher.modules())
        )
        self.assertFalse(
            any(isinstance(module, nn.GroupNorm) for module in teacher.modules())
        )
        self.assertTrue(
            any(isinstance(module, PaperAdditiveUpBlock) for module in teacher.modules())
        )

    def test_forward_supports_odd_spatial_sizes(self) -> None:
        student = create_student_unet(8, architecture="paper").eval()
        output, feature = student.forward_with_features(torch.randn(1, 15, 65, 97))
        self.assertEqual(tuple(output.shape), (1, 3, 65, 97))
        self.assertEqual(tuple(feature.shape), (1, 8, 65, 97))
        self.assertGreaterEqual(float(output.min()), 0.0)
        self.assertLessEqual(float(output.max()), 1.0)

    def test_unversioned_checkpoint_remains_legacy(self) -> None:
        checkpoint = {"arguments": {}}
        self.assertEqual(checkpoint_architecture(checkpoint), "legacy")
        self.assertEqual(checkpoint_normalization(checkpoint), "groupnorm")

    def test_meta_profiler_handles_full_paper_resolution(self) -> None:
        student = create_student_unet(8, architecture="paper")
        self.assertGreater(convolution_macs(student, (1, 15, 540, 960)), 0)


if __name__ == "__main__":
    unittest.main()
