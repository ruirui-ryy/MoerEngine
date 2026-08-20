"""Tests for controlled Teacher output and loss ablations."""

from __future__ import annotations

import unittest

import torch

try:
    from .losses import MaskedL1Loss, PaperSpatialLoss
    from .model import create_teacher_unet
except ImportError:
    from losses import MaskedL1Loss, PaperSpatialLoss  # type: ignore[no-redef]
    from model import create_teacher_unet  # type: ignore[no-redef]


class ExperimentAblationTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
