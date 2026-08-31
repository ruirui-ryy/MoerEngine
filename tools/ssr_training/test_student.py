"""Unit tests for the compact Student and knowledge-distillation path."""

from __future__ import annotations

import unittest
from argparse import Namespace

import torch

from tools.ssr_training.losses import (
    MaskedL1Loss,
    TemporalSmapeLoss,
    masked_feature_l2_loss,
)
from tools.ssr_training.model import (
    StudentFeatureAlignment,
    create_student_unet,
    create_teacher_unet,
)
from tools.ssr_training.losses import PaperSpatialLoss
from tools.ssr_training.train_student import _create_losses, _unroll_student_sequence


class StudentModelTests(unittest.TestCase):
    def test_student_paper_loss_accepts_masked_l1_blend(self) -> None:
        arguments = Namespace(
            spatial_loss="paper",
            ms_ssim_weight=0.9,
            vgg_weight=0.0,
            masked_l1_weight=0.05,
            masked_chroma_weight=0.10,
            masked_chroma_direction_weight=0.05,
            target_chroma_gain=4.0,
            vgg_weights=None,
            vgg_download_directory=None,
            temporal_epsilon=1e-3,
        )
        spatial, _ = _create_losses(arguments, torch.device("cpu"))
        self.assertIsInstance(spatial, PaperSpatialLoss)
        self.assertEqual(spatial.masked_l1_weight, 0.05)
        self.assertEqual(spatial.masked_chroma_weight, 0.10)
        self.assertEqual(spatial.masked_chroma_direction_weight, 0.05)
        self.assertEqual(spatial.target_chroma_gain, 4.0)

    def test_student_is_compact_and_exposes_final_decoder_feature(self) -> None:
        student = create_student_unet(16)
        teacher = create_teacher_unet(32)
        value = torch.randn(1, 15, 32, 32)
        output, feature = student.forward_with_features(value)
        self.assertEqual(tuple(output.shape), (1, 3, 32, 32))
        self.assertEqual(tuple(feature.shape), (1, 16, 32, 32))
        self.assertLess(student.parameter_count, teacher.parameter_count * 0.2)

    def test_masked_feature_loss_resizes_mask_and_detaches_teacher(self) -> None:
        student_feature = torch.zeros(1, 2, 4, 4, requires_grad=True)
        teacher_feature = torch.ones(1, 2, 4, 4, requires_grad=True)
        mask = torch.ones(1, 1, 8, 8)
        loss = masked_feature_l2_loss(student_feature, teacher_feature, mask)
        self.assertAlmostEqual(float(loss.detach()), 1.0, places=6)
        loss.backward()
        self.assertIsNotNone(student_feature.grad)
        self.assertIsNone(teacher_feature.grad)

    def test_distillation_unroll_keeps_teacher_frozen(self) -> None:
        torch.manual_seed(3)
        student = create_student_unet(2)
        teacher = create_teacher_unet(2)
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        alignment = StudentFeatureAlignment(2, 2)
        frame_count = 2
        height = width = 16
        sample = {
            "current": torch.rand(1, frame_count, 9, height, width),
            "target": torch.rand(1, frame_count, 3, height, width),
            "mask": torch.ones(1, frame_count, 1, height, width),
            "glossy_grid": torch.zeros(1, frame_count, height, width, 2),
            "geometry_grid": torch.zeros(1, frame_count, height, width, 2),
            "glossy_valid": torch.ones(1, frame_count, 1, height, width),
            "geometry_valid": torch.ones(1, frame_count, 1, height, width),
        }
        result = _unroll_student_sequence(
            student,
            teacher,
            alignment,
            MaskedL1Loss(),
            TemporalSmapeLoss(1e-3),
            sample,
            spatial_weight=0.9,
            temporal_weight=0.1,
            gt_weight=1.0,
            kd_weight=1.0,
            feature_weight=1.0,
        )
        result["objective_loss"].backward()
        self.assertTrue(any(p.grad is not None for p in student.parameters()))
        self.assertTrue(any(p.grad is not None for p in alignment.parameters()))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(torch.isfinite(result["objective_loss"]))

    def test_direct_ablation_has_zero_kd_metrics(self) -> None:
        student = create_student_unet(2)
        teacher = create_teacher_unet(2)
        alignment = StudentFeatureAlignment(2, 2)
        sample = {
            "current": torch.rand(1, 1, 9, 16, 16),
            "target": torch.rand(1, 1, 3, 16, 16),
            "mask": torch.ones(1, 1, 1, 16, 16),
            "glossy_grid": torch.zeros(1, 1, 16, 16, 2),
            "geometry_grid": torch.zeros(1, 1, 16, 16, 2),
            "glossy_valid": torch.ones(1, 1, 1, 16, 16),
            "geometry_valid": torch.ones(1, 1, 1, 16, 16),
        }
        result = _unroll_student_sequence(
            student, teacher, alignment, MaskedL1Loss(), TemporalSmapeLoss(),
            sample, spatial_weight=1.0, temporal_weight=0.0,
            gt_weight=1.0, kd_weight=0.0, feature_weight=1.0,
        )
        self.assertEqual(float(result["kd_loss"].detach()), 0.0)
        result["objective_loss"].backward()
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(all(p.grad is None for p in alignment.parameters()))

    def test_history_dropout_clears_recurrent_inputs(self) -> None:
        student = create_student_unet(2)
        teacher = create_teacher_unet(2)
        alignment = StudentFeatureAlignment(2, 2)
        sample = {
            "current": torch.rand(1, 2, 9, 16, 16),
            "target": torch.rand(1, 2, 3, 16, 16),
            "mask": torch.ones(1, 2, 1, 16, 16),
            "glossy_grid": torch.zeros(1, 2, 16, 16, 2),
            "geometry_grid": torch.zeros(1, 2, 16, 16, 2),
            "glossy_valid": torch.ones(1, 2, 1, 16, 16),
            "geometry_valid": torch.ones(1, 2, 1, 16, 16),
        }
        result = _unroll_student_sequence(
            student,
            teacher,
            alignment,
            MaskedL1Loss(),
            TemporalSmapeLoss(),
            sample,
            spatial_weight=0.9,
            temporal_weight=0.1,
            gt_weight=1.0,
            kd_weight=1.0,
            feature_weight=1.0,
            history_dropout_probability=1.0,
        )
        self.assertEqual(
            int(torch.count_nonzero(result["recurrent_inputs"][1][:, 9:])),
            0,
        )


if __name__ == "__main__":
    unittest.main()
