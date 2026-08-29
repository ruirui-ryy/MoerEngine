"""Tests for the Student deployment export contract."""

from __future__ import annotations

import unittest
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import torch

from tools.ssr_training.dataset import INPUT_CHANNEL_NAMES
from tools.ssr_training.export_student_onnx import (
    _build_manifest,
    _load_deployment_checkpoint,
    _load_student_checkpoint,
    _make_validation_input,
    export_student_onnx,
)
from tools.ssr_training.model import create_student_unet, create_teacher_unet


class StudentOnnxExportTests(unittest.TestCase):
    @staticmethod
    @contextmanager
    def _temporary_stem() -> Iterator[Path]:
        root = Path("target").resolve()
        root.mkdir(parents=True, exist_ok=True)
        stem = root / f"test_student_export_{uuid.uuid4().hex}"
        try:
            yield stem
        finally:
            stem.with_suffix(".pt").unlink(missing_ok=True)
            stem.with_suffix(".onnx").unlink(missing_ok=True)
            stem.with_suffix(".onnx.json").unlink(missing_ok=True)

    def _write_checkpoint(self, stem: Path, *, model_kind: str = "student") -> Path:
        model = create_student_unet(2)
        path = stem.with_suffix(".pt")
        torch.save(
            {
                "model": model_kind,
                "model_state_dict": model.state_dict(),
                "epoch": 12,
                "global_step": 34,
                "best_validation_loss": 0.25,
                "base_channels": 2,
                "input_channel_names": INPUT_CHANNEL_NAMES,
                "arguments": {"output_mode": "direct"},
            },
            path,
        )
        return path

    def test_checkpoint_loader_rejects_non_student(self) -> None:
        with self._temporary_stem() as stem:
            path = self._write_checkpoint(stem, model_kind="teacher")
            with self.assertRaisesRegex(ValueError, "not a Student"):
                _load_student_checkpoint(path, torch.device("cpu"))

    def test_deployment_loader_accepts_paper_teacher(self) -> None:
        with self._temporary_stem() as stem:
            model = create_teacher_unet(
                2, architecture="paper", normalization="none"
            )
            path = stem.with_suffix(".pt")
            torch.save(
                {
                    "model": "teacher",
                    "architecture": "paper",
                    "normalization": "none",
                    "model_state_dict": model.state_dict(),
                    "base_channels": 2,
                    "input_channel_names": INPUT_CHANNEL_NAMES,
                    "arguments": {"output_mode": "direct"},
                },
                path,
            )
            loaded, checkpoint = _load_deployment_checkpoint(
                path, torch.device("cpu")
            )
            onnx_path = stem.with_suffix(".onnx")
            onnx_path.write_bytes(b"placeholder")
            manifest = _build_manifest(
                path, onnx_path, checkpoint, loaded, 32, 48, 17, None
            )
        self.assertEqual(manifest["model"], "teacher")
        self.assertEqual(manifest["network"]["architecture"], "paper")
        self.assertEqual(manifest["input"]["shape"], [1, 15, 32, 48])

    def test_validation_input_obeys_channel_ranges(self) -> None:
        value = _make_validation_input(
            16, 20, seed=3, device=torch.device("cpu")
        )
        self.assertEqual(tuple(value.shape), (1, 15, 16, 20))
        self.assertGreater(float(value[:, 3:5].max()), 1.0)
        self.assertLessEqual(float(value[:, 3:5].max()), 2.0)
        self.assertGreaterEqual(float(value[:, 5:7].min()), -1.0)
        self.assertLessEqual(float(value[:, 5:7].max()), 1.0)
        self.assertGreater(float(value[:, 7:8].max()), 1.0)
        self.assertLessEqual(float(value[:, 7:8].max()), 2.0)
        unit_range = torch.cat(
            (value[:, :3], value[:, 8:9], value[:, 9:]), dim=1
        )
        self.assertGreaterEqual(float(unit_range.min()), 0.0)
        self.assertLessEqual(float(unit_range.max()), 1.0)

    def test_manifest_records_fixed_recurrent_contract(self) -> None:
        with self._temporary_stem() as stem:
            checkpoint_path = self._write_checkpoint(stem)
            onnx_path = stem.with_suffix(".onnx")
            onnx_path.write_bytes(b"placeholder")
            model, checkpoint = _load_student_checkpoint(
                checkpoint_path, torch.device("cpu")
            )
            manifest = _build_manifest(
                checkpoint_path,
                onnx_path,
                checkpoint,
                model,
                64,
                96,
                17,
                validation=None,
            )
        self.assertEqual(manifest["input"]["shape"], [1, 15, 64, 96])
        self.assertEqual(manifest["output"]["shape"], [1, 3, 64, 96])
        self.assertEqual(manifest["input"]["channel_names"], list(INPUT_CHANNEL_NAMES))
        self.assertEqual(manifest["input"]["lobe_radius_range"], [0.0, 2.0])
        self.assertEqual(manifest["input"]["edge_factor_range"], [0.0, 2.0])
        self.assertFalse(manifest["network"]["distillation_alignment_included"])
        self.assertEqual(manifest["output"]["encoding"], "reinhard_ldr")

    @unittest.skipUnless(
        find_spec("onnx") is not None and find_spec("onnxruntime") is not None,
        "ONNX deployment dependencies are not installed",
    )
    def test_actual_onnx_export_matches_pytorch(self) -> None:
        with self._temporary_stem() as stem:
            checkpoint_path = self._write_checkpoint(stem)
            onnx_path = stem.with_suffix(".onnx")
            manifest_path = export_student_onnx(
                checkpoint_path,
                onnx_path,
                height=32,
                width=48,
                absolute_tolerance=5e-4,
            )
            self.assertTrue(onnx_path.is_file())
            self.assertTrue(manifest_path.is_file())

    @unittest.skipUnless(
        find_spec("onnx") is not None,
        "ONNX deployment dependency is not installed",
    )
    def test_failed_validation_preserves_existing_model(self) -> None:
        with self._temporary_stem() as stem:
            checkpoint_path = self._write_checkpoint(stem)
            onnx_path = stem.with_suffix(".onnx")
            onnx_path.write_bytes(b"known-good")
            with patch(
                "tools.ssr_training.export_student_onnx._validate_with_onnxruntime",
                side_effect=RuntimeError("parity failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "parity failed"):
                    export_student_onnx(
                        checkpoint_path,
                        onnx_path,
                        height=32,
                        width=48,
                    )
            self.assertEqual(onnx_path.read_bytes(), b"known-good")
            self.assertFalse(
                onnx_path.with_name(onnx_path.name + ".exporting").exists()
            )


if __name__ == "__main__":
    unittest.main()
