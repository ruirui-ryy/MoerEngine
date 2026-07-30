"""Overfit the baseline SSR U-Net on one exported frame.

This is a pipeline verification tool, not a production training recipe. By
default it repeatedly trains on one mask-rich 256x256 crop from frame_015593.

Example:

    python tools/ssr_training/train_overfit.py --steps 1000
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

try:
    from .dataset import INPUT_CHANNEL_NAMES, SsrTrainingSample, load_training_sample
    from .losses import MaskedL1Loss
    from .model import create_baseline_unet
except ImportError:
    from dataset import (  # type: ignore[no-redef]
        INPUT_CHANNEL_NAMES,
        SsrTrainingSample,
        load_training_sample,
    )
    from losses import MaskedL1Loss  # type: ignore[no-redef]
    from model import create_baseline_unet  # type: ignore[no-redef]


DEFAULT_FRAME_DIRECTORY = Path(
    "target/bin/Debug/saved/ssr_dataset/frame_015593"
)


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _validate_crop_size(
    sample: SsrTrainingSample,
    crop_size: int,
) -> tuple[int, int]:
    if crop_size <= 0:
        raise ValueError("crop-size must be positive")
    height, width = sample.input.shape[1:]
    if crop_size > height or crop_size > width:
        raise ValueError(
            f"Crop {crop_size}x{crop_size} does not fit frame {height}x{width}"
        )
    return height, width


def _mask_rich_crop_origin(
    mask: np.ndarray,
    crop_size: int,
    rng: np.random.Generator,
    *,
    attempts: int = 128,
) -> tuple[int, int]:
    """Choose a crop containing a high ratio of reflective pixels."""

    height, width = mask.shape
    valid_coordinates = np.argwhere(mask > 0.5)
    if valid_coordinates.size == 0:
        raise ValueError("The frame contains no valid reflection-mask pixels")

    best_origin = (0, 0)
    best_valid_count = -1
    for _ in range(attempts):
        y, x = valid_coordinates[int(rng.integers(0, len(valid_coordinates)))]
        top_offset = int(rng.integers(0, crop_size))
        left_offset = int(rng.integers(0, crop_size))
        top = int(np.clip(y - top_offset, 0, height - crop_size))
        left = int(np.clip(x - left_offset, 0, width - crop_size))
        valid_count = int(
            np.count_nonzero(
                mask[top : top + crop_size, left : left + crop_size] > 0.5
            )
        )
        if valid_count > best_valid_count:
            best_valid_count = valid_count
            best_origin = (top, left)
    return best_origin


def _crop_numpy(
    sample: SsrTrainingSample,
    origin: tuple[int, int],
    crop_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    top, left = origin
    row_slice = slice(top, top + crop_size)
    column_slice = slice(left, left + crop_size)
    return (
        np.ascontiguousarray(sample.input[:, row_slice, column_slice]),
        np.ascontiguousarray(sample.target[:, row_slice, column_slice]),
        np.ascontiguousarray(sample.mask[:, row_slice, column_slice]),
    )


def _make_batch(
    sample: SsrTrainingSample,
    *,
    crop_size: int,
    batch_size: int,
    fixed_origin: tuple[int, int],
    random_crops: bool,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for _ in range(batch_size):
        origin = (
            _mask_rich_crop_origin(sample.mask[0], crop_size, rng, attempts=32)
            if random_crops
            else fixed_origin
        )
        input_crop, target_crop, mask_crop = _crop_numpy(
            sample,
            origin,
            crop_size,
        )
        inputs.append(input_crop)
        targets.append(target_crop)
        masks.append(mask_crop)

    return (
        torch.from_numpy(np.stack(inputs)).to(device),
        torch.from_numpy(np.stack(targets)).to(device),
        torch.from_numpy(np.stack(masks)).to(device),
    )


def _evaluate_crop(
    model: torch.nn.Module,
    loss_function: MaskedL1Loss,
    input_crop: torch.Tensor,
    target_crop: torch.Tensor,
    mask_crop: torch.Tensor,
) -> tuple[float, torch.Tensor]:
    model.eval()
    with torch.no_grad():
        prediction = model(input_crop)
        loss = loss_function(prediction, target_crop, mask_crop)
    return float(loss.item()), prediction


def _to_image(chw: np.ndarray) -> Image.Image:
    hwc = np.clip(chw[:3].transpose(1, 2, 0), 0.0, 1.0)
    return Image.fromarray(np.rint(hwc * 255.0).astype(np.uint8), mode="RGB")


def _mask_image(mask: np.ndarray) -> Image.Image:
    gray = np.rint(np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(np.repeat(gray[..., None], 3, axis=2), mode="RGB")


def _titled(image: Image.Image, title: str) -> Image.Image:
    title_height = 28
    result = Image.new("RGB", (image.width, image.height + title_height), "white")
    result.paste(image, (0, title_height))
    ImageDraw.Draw(result).text((8, 7), title, fill="black")
    return result


def _save_preview(
    path: Path,
    input_crop: np.ndarray,
    target_crop: np.ndarray,
    mask_crop: np.ndarray,
    prediction: np.ndarray,
    title_suffix: str,
) -> None:
    masked_prediction = prediction * mask_crop
    absolute_error = np.abs(masked_prediction - target_crop * mask_crop)
    entries = (
        ("Noisy SSR", _to_image(input_crop[0:3])),
        ("Ground Truth", _to_image(target_crop)),
        ("Prediction", _to_image(prediction)),
        ("Masked Prediction", _to_image(masked_prediction)),
        ("Absolute Error x4", _to_image(absolute_error * 4.0)),
        ("Reflection Mask", _mask_image(mask_crop[0])),
    )
    tile_width = entries[0][1].width
    tile_height = entries[0][1].height + 28
    canvas = Image.new("RGB", (tile_width * 3, tile_height * 2), "white")
    for index, (title, image) in enumerate(entries):
        tile = _titled(image, f"{title} - {title_suffix}")
        canvas.paste(
            tile,
            ((index % 3) * tile_width, (index // 3) * tile_height),
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    arguments: argparse.Namespace,
    step: int,
    initial_loss: float,
    final_loss: float,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "input_channel_names": INPUT_CHANNEL_NAMES,
            "input_channels": 15,
            "output_channels": 3,
            "base_channels": arguments.base_channels,
            "initial_loss": initial_loss,
            "final_loss": final_loss,
        },
        path,
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overfit the baseline SSR U-Net on one exported frame"
    )
    parser.add_argument(
        "frame_directory",
        nargs="?",
        type=Path,
        default=DEFAULT_FRAME_DIRECTORY,
        help=f"SSR frame directory (default: {DEFAULT_FRAME_DIRECTORY})",
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device such as auto, cpu, or cuda",
    )
    parser.add_argument(
        "--random-crops",
        action="store_true",
        help="Select a new mask-rich crop each step instead of overfitting one crop",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=None,
        help="Output directory (default: <frame>/overfit)",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if arguments.steps <= 0:
        raise ValueError("steps must be positive")
    if arguments.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    if arguments.base_channels <= 0:
        raise ValueError("base-channels must be positive")
    if arguments.log_interval <= 0:
        raise ValueError("log-interval must be positive")

    random.seed(arguments.seed)
    np.random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(arguments.seed)
    rng = np.random.default_rng(arguments.seed)

    device = _select_device(arguments.device)
    output_directory = (
        arguments.output_directory
        if arguments.output_directory is not None
        else arguments.frame_directory / "overfit"
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    print(f"Loading {arguments.frame_directory.resolve()}")
    sample = load_training_sample(arguments.frame_directory)
    _validate_crop_size(sample, arguments.crop_size)
    fixed_origin = _mask_rich_crop_origin(
        sample.mask[0],
        arguments.crop_size,
        rng,
    )
    fixed_input_np, fixed_target_np, fixed_mask_np = _crop_numpy(
        sample,
        fixed_origin,
        arguments.crop_size,
    )
    fixed_input = torch.from_numpy(fixed_input_np[None]).to(device)
    fixed_target = torch.from_numpy(fixed_target_np[None]).to(device)
    fixed_mask = torch.from_numpy(fixed_mask_np[None]).to(device)

    model = create_baseline_unet(arguments.base_channels).to(device)
    loss_function = MaskedL1Loss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=arguments.learning_rate,
        weight_decay=arguments.weight_decay,
    )

    initial_loss, initial_prediction = _evaluate_crop(
        model,
        loss_function,
        fixed_input,
        fixed_target,
        fixed_mask,
    )
    _save_preview(
        output_directory / "preview_initial.png",
        fixed_input_np,
        fixed_target_np,
        fixed_mask_np,
        initial_prediction[0].detach().cpu().numpy(),
        "initial",
    )

    mask_ratio = float(fixed_mask_np.mean())
    print(
        f"Device={device}, parameters={model.parameter_count:,}, "
        f"crop_origin={fixed_origin}, mask_ratio={mask_ratio:.2%}"
    )
    print(f"Initial masked L1: {initial_loss:.6f}")

    history: list[dict[str, float | int]] = [
        {"step": 0, "loss": initial_loss}
    ]
    start_time = time.perf_counter()
    for step in range(1, arguments.steps + 1):
        input_batch, target_batch, mask_batch = _make_batch(
            sample,
            crop_size=arguments.crop_size,
            batch_size=arguments.batch_size,
            fixed_origin=fixed_origin,
            random_crops=arguments.random_crops,
            rng=rng,
            device=device,
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(input_batch)
        loss = loss_function(prediction, target_batch, mask_batch)
        loss.backward()
        if arguments.gradient_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                arguments.gradient_clip,
            )
        optimizer.step()

        if step % arguments.log_interval == 0 or step == arguments.steps:
            elapsed = time.perf_counter() - start_time
            loss_value = float(loss.item())
            history.append(
                {
                    "step": step,
                    "loss": loss_value,
                    "elapsed_seconds": elapsed,
                }
            )
            print(
                f"step {step:5d}/{arguments.steps}: "
                f"loss={loss_value:.6f}, elapsed={elapsed:.1f}s"
            )

    final_loss, final_prediction = _evaluate_crop(
        model,
        loss_function,
        fixed_input,
        fixed_target,
        fixed_mask,
    )
    elapsed_seconds = time.perf_counter() - start_time
    _save_preview(
        output_directory / "preview_final.png",
        fixed_input_np,
        fixed_target_np,
        fixed_mask_np,
        final_prediction[0].detach().cpu().numpy(),
        "final",
    )
    _save_checkpoint(
        output_directory / "baseline_unet_overfit.pt",
        model=model,
        optimizer=optimizer,
        arguments=arguments,
        step=arguments.steps,
        initial_loss=initial_loss,
        final_loss=final_loss,
    )

    log: dict[str, Any] = {
        "frame_directory": str(arguments.frame_directory.resolve()),
        "device": str(device),
        "steps": arguments.steps,
        "crop_size": arguments.crop_size,
        "crop_origin": list(fixed_origin),
        "mask_ratio": mask_ratio,
        "random_crops": arguments.random_crops,
        "base_channels": arguments.base_channels,
        "parameter_count": model.parameter_count,
        "learning_rate": arguments.learning_rate,
        "weight_decay": arguments.weight_decay,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "elapsed_seconds": elapsed_seconds,
        "history": history,
    }
    with (output_directory / "training_log.json").open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(log, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    print(f"Final masked L1: {final_loss:.6f}")
    print(f"Loss ratio: {final_loss / max(initial_loss, 1e-8):.4f}")
    print(f"Wrote checkpoint, previews, and log to {output_directory.resolve()}")


if __name__ == "__main__":
    main()
