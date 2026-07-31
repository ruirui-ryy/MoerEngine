# MoerEngine Neural SSR Training Data

This directory converts exported MoerEngine SSR frames into the 15-channel
input described by *Lightweight Neural Screen-Space Reflections for Mobile
Rendering*.

## Inspect an exported frame

```powershell
python tools/ssr_training/inspect_sample.py `
    target/bin/Debug/saved/ssr_dataset/frame_015593
```

The command writes channel previews, an overview image, and
`inspection_stats.json` to the frame's `inspection` directory.

Use `--no-reinhard` only when inspecting raw HDR values:

```powershell
python tools/ssr_training/inspect_sample.py FRAME_DIRECTORY --no-reinhard
```

## Dataset layout

`load_training_sample()` returns channel-first float32 arrays:

- `input`: `[15, H, W]`
- `target`: `[3, H, W]`
- `mask`: `[1, H, W]`

Input channel order:

1. tone-mapped noisy SSR RGB;
2. glossy-lobe major radius, minor radius, and major direction XY;
3. edge factor;
4. normalized hit distance;
5. tone-mapped glossy-motion history RGB;
6. tone-mapped geometry-motion history RGB.

All HDR color tensors use the same Reinhard transform. Invalid SSR and history
colors are zeroed using their exported validity channels. Auxiliary features
remain in their exported numeric ranges.

## PyTorch usage

```python
from tools.ssr_training.dataset import SsrFrameDataset

dataset = SsrFrameDataset(
    "target/bin/Debug/saved/ssr_dataset",
    crop_size=256,
    seed=7,
)
sample = dataset[0]
```

The current class loads independent frames. Paper-equivalent recurrent training
will require a sequence dataset with continuous 10-frame clips and feedback
from previous network outputs.

## Baseline model

`model.py` provides a five-level shared-encoder U-Net:

- 15 input channels;
- two `3x3 Conv + GroupNorm + SiLU` operations per feature block;
- stride-2 convolutional downsampling;
- bilinear upsampling and skip concatenation;
- 3-channel sigmoid output in Reinhard LDR space.

This model verifies the data and optimization pipeline. It is not yet the
paper's dual-stream teacher or compressed student.

## Capture a continuous sequence

In the editor's `Raster > SSR > Automatic Sequence Capture` section:

1. Select a non-temporal AA mode and enable SSR.
2. Set `Sequence Frames` (10 matches the paper's clip length).
3. Set `Recording Stride`; the default records one pose every four render
   frames.
4. Click `Record Camera Sequence`, then return to the viewport and move the
   camera until all poses are recorded. Recording waits for the first detected
   camera movement, so navigating away from the UI does not consume the clip.
5. Click `Capture Recorded Sequence + GT`.

The engine replays and locks each pose, captures the SSR inputs on the first
render at that pose, accumulates the configured GT SPP, exports the completed
sample, and advances automatically. Output is written as:

```text
saved/ssr_dataset/sequence_NNNNNN/
  sequence.json
  frame_0000/
  frame_0001/
  ...
```

`frame_0000/metadata.json` explicitly contains `"history_valid": false`.
Later frames contain history reprojected from the preceding recorded pose.
Scene geometry and lighting must remain static during replay; changing the
scene or resizing the window cancels the capture.

Each new sequence frame also contains:

- `ssr_reprojection_glossy.bin`: previous UV XY, glossy validity, reserved;
- `ssr_reprojection_geometry.bin`: previous UV XY, geometry validity, reserved.

`SsrSequenceDataset` reads these mappings and returns contiguous recurrent
clips. Every frame in a clip uses the same mask-rich crop. Full-frame previous
UVs are converted to crop-local PyTorch grids; mappings that point outside the
crop are invalidated.

```python
from tools.ssr_training import SsrSequenceDataset

dataset = SsrSequenceDataset(
    "target/bin/Debug/saved/ssr_dataset",
    clip_length=10,
    crop_size=256,
    minimum_mask_fraction=0.01,
    seed=7,
)
clip = dataset[0]
```

Returned tensors:

- `current`: `[T,9,H,W]`, current noisy RGB plus six auxiliary features;
- `target`: `[T,3,H,W]`;
- `mask`: `[T,1,H,W]`;
- `glossy_grid`, `geometry_grid`: `[T,H,W,2]` for
  `torch.nn.functional.grid_sample(..., align_corners=False)`;
- `glossy_valid`, `geometry_valid`: `[T,1,H,W]`.

At recurrent step `t`, warp the previous network prediction with both grids,
apply the corresponding validity masks, and concatenate the resulting six
history channels with `current[t]`. This reconstructs the paper's 15-channel
input without treating the exported raw-history colors as network feedback.
`build_recurrent_input()` implements this operation with
`grid_sample(..., align_corners=False)`.

`SsrFrameDataset` still discovers frame directories recursively and remains
available for independent-frame baseline experiments.

## Masked loss

`losses.py` provides `masked_l1_loss()` and `MaskedL1Loss`. The loss averages
absolute RGB error only over pixels selected by the ground-truth reflection
mask. An empty-mask crop returns a differentiable zero instead of NaN.

## Single-frame overfit

The default command trains on one fixed, mask-rich `256x256` crop from
`frame_015593`:

```powershell
python tools/ssr_training/train_overfit.py
```

The default output directory is `<frame>/overfit` and contains:

- `baseline_unet_overfit.pt`: model and optimizer checkpoint;
- `training_log.json`: configuration and loss history;
- `preview_initial.png`: prediction before optimization;
- `preview_final.png`: prediction after optimization.

Useful development options:

```powershell
python tools/ssr_training/train_overfit.py `
    FRAME_DIRECTORY `
    --steps 1000 `
    --crop-size 256 `
    --base-channels 16 `
    --device cuda
```

Pass `--random-crops` to train on different mask-rich crops from the same frame.
That tests more of one frame, but it is still not a substitute for a diverse,
sequence-based training dataset.
