"""Tests for controlled Teacher output and loss ablations."""

from __future__ import annotations

import unittest

import torch

try:
    from .losses import (
        MaskedL1Loss,
        MaskedOpponentChromaLoss,
        MaskedOpponentChromaDirectionLoss,
        PaperSpatialLoss,
    )
    from .model import create_teacher_unet
except ImportError:
    from losses import (  # type: ignore[no-redef]
        MaskedL1Loss,
        MaskedOpponentChromaLoss,
        MaskedOpponentChromaDirectionLoss,
        PaperSpatialLoss,
    )
    from model import create_teacher_unet  # type: ignore[no-redef]


class ExperimentAblationTests(unittest.TestCase):
    def test_opponent_chroma_ignores_equal_rgb_luminance_changes(self) -> None:
        prediction = torch.full((1, 3, 4, 4), 0.8)
        target = torch.full((1, 3, 4, 4), 0.2)
        mask = torch.ones((1, 1, 4, 4))

        loss = MaskedOpponentChromaLoss()(prediction, target, mask)

        self.assertEqual(float(loss), 0.0)

    def test_opponent_chroma_penalizes_hue_error_inside_mask(self) -> None:
        prediction = torch.zeros((1, 3, 2, 2))
        target = torch.zeros_like(prediction)
        target[:, 0, 0, 0] = 1.0
        mask = torch.zeros((1, 1, 2, 2))
        mask[:, :, 0, 0] = 1.0

        loss = MaskedOpponentChromaLoss()(prediction, target, mask)

        self.assertAlmostEqual(float(loss), 0.375, places=6)

    def test_target_chroma_gain_emphasizes_saturated_pixels(self) -> None:
        target = torch.zeros((1, 3, 1, 2))
        target[:, :, 0, 0] = torch.tensor((1.0, 0.0, 0.0))
        prediction = target.clone()
        prediction[:, :, 0, 0] = torch.tensor((0.0, 1.0, 0.0))
        prediction[:, :, 0, 1] = torch.tensor((0.1, 0.0, 0.0))
        mask = torch.ones((1, 1, 1, 2))

        uniform = MaskedOpponentChromaLoss()(prediction, target, mask)
        weighted = MaskedOpponentChromaLoss(target_chroma_gain=4.0)(
            prediction,
            target,
            mask,
        )

        self.assertGreater(float(weighted), float(uniform))

    def test_chroma_direction_rejects_wrong_hue_with_same_magnitude(self) -> None:
        target = torch.zeros((1, 3, 1, 1))
        prediction = torch.zeros_like(target)
        target[:, 0] = 1.0
        prediction[:, 2] = 1.0
        mask = torch.ones((1, 1, 1, 1))

        wrong = MaskedOpponentChromaDirectionLoss()(prediction, target, mask)
        correct = MaskedOpponentChromaDirectionLoss()(target, target, mask)

        self.assertGreater(float(wrong), 1.5)
        self.assertLess(float(correct), 1e-6)

    def test_chroma_direction_has_finite_gradient_at_zero_prediction(self) -> None:
        prediction = torch.zeros((1, 3, 2, 2), requires_grad=True)
        target = torch.zeros_like(prediction)
        target[:, 0] = 1.0
        mask = torch.ones((1, 1, 2, 2))

        loss = MaskedOpponentChromaDirectionLoss()(prediction, target, mask)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_residual_teacher_starts_as_raw_ssr_identity(self) -> None:
        model = create_teacher_unet(8, output_mode="residual").eval()
        value = torch.rand((1, 15, 32, 32))

        with torch.no_grad():
            output = model(value)

        torch.testing.assert_close(output, value[:, 0:3], rtol=0.0, atol=0.0)
        self.assertEqual(float(model.output_head.weight.abs().sum()), 0.0)

    def test_masked_l1_weight_blends_with_paper_objective(self) -> None:
        prediction = torch.rand((1, 3, 64, 64))
        target = torch.rand((1, 3, 64, 64))
        mask = torch.ones((1, 1, 64, 64))
        loss = PaperSpatialLoss(
            ms_ssim_weight=1.0,
            vgg_weight=0.0,
            masked_l1_weight=0.1,
        )

        total, ms_ssim, _ = loss.components(prediction, target, mask)
        expected = 0.9 * ms_ssim + 0.1 * MaskedL1Loss()(
            prediction,
            target,
            mask,
        )

        torch.testing.assert_close(total, expected)

    def test_chroma_weight_blends_without_changing_luminance_objective(self) -> None:
        prediction = torch.rand((1, 3, 64, 64))
        target = torch.rand((1, 3, 64, 64))
        mask = torch.ones((1, 1, 64, 64))
        loss = PaperSpatialLoss(
            ms_ssim_weight=1.0,
            vgg_weight=0.0,
            masked_l1_weight=0.05,
            masked_chroma_weight=0.05,
        )

        total, ms_ssim, _ = loss.components(prediction, target, mask)
        expected = (
            0.90 * ms_ssim
            + 0.05 * MaskedL1Loss()(prediction, target, mask)
            + 0.05 * MaskedOpponentChromaLoss()(prediction, target, mask)
        )

        torch.testing.assert_close(total, expected)


if __name__ == "__main__":
    unittest.main()
