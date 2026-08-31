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

To separate screen-space coverage loss from hit-radiance mismatch, inspect a
frame or complete sequence with:

```powershell
python tools/ssr_training/diagnose_radiance_contract.py CAPTURE_DIRECTORY
```

`SSR hit rate inside mask` measures missing screen-space coverage, while the
`Hit-conditioned` ratio compares SSR and GT only where SSR found a hit. For the
engine's `Constant White Incident Radiance Test`, use GT `1 spp`; the diagnostic
forces the same ideal-mirror direction in SSR and GT, and the script also prints
`PRIMARY WEIGHT TEST: PASS/FAIL`.
Constant-radiance diagnostic sequences are rejected by recurrent training.

For a radiance-decomposition capture exported with `Radiance Decomposition
Test`, run:

```powershell
python tools/ssr_training/diagnose_radiance_decomposition.py CAPTURE_DIRECTORY
```

The diagnostic records the SSR incident radiance and primary sample weight,
Raster lighting before AO with and without directional shadows, and the
separately accumulated GT environment-path contribution and path count. It also
evaluates supported direct lighting (directional plus point lights) at the same
SSR hit for the camera view, the reflected-ray view, and RT visibility. This
separates unsupported Raster light types, BRDF view-direction changes, and
Raster/RT visibility. The script reports
additive linear-HDR energy fractions; GT geometry/emissive energy is total GT
minus the environment split. Decomposition metadata uses
New captures use `ssr_radiance_decomposition_v4`; the added primary-ray AOV
reports whether the exact SSR stochastic ray (including its realtime origin
bias) hits the TLAS, whether its hit distance agrees with the screen-space hit,
and how far the reconstructed screen hit lies off the world-space ray. The
script remains compatible with v2/v3 captures. Both frame and recurrent training loaders
reject these diagnostic captures. Disable the test before collecting production
training data.

When `Composite Accumulated 1spp Reference` is enabled and has accumulated at
least one frame, decomposition export also records the existing FP32 running
mean as `ssr_long_term_accumulation`. Comparing this with an equal-spp GT removes
the bias of comparing one stochastic SSR realization with a converged target.

New production sequences also declare
`raster_direct_lighting_contract = "gt_aligned_diffuse_specular"`. Sequence
training rejects older captures made with the legacy reversed-F0/specular-only
Raster BRDF, because their screen-color-at-hit radiance is a different input
distribution.

Corrected exports additionally declare
`ground_truth_instance_transform_contract =
"vulkan_row_major_object_to_world_v1"`. Older captures used a transposed Vulkan
TLAS instance transform that discarded node translation, so both frame and
sequence training loaders reject them. Re-export production training data after
the transform fix; do not mix old GT targets with corrected captures.

GT material sampling is additionally versioned as
`ground_truth_material_contract = "raster_aligned_bc5_orm_v1"`. This contract
reconstructs positive-Z BC5 normals, uses the same tangent basis as Raster, and
applies the same texture-packing and material factors to metal/rough inputs.
Training loaders reject captures made with the legacy RT-only decoding.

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

New captures default to deterministic stochastic glossy SSR. Each eligible
pixel samples one GGX visible-normal (VNDF) reflection ray from its primary
normal, view direction, and roughness. The screen-space hit color is incident
radiance; before export it is multiplied by the same `F * G1(L)` VNDF Monte
Carlo weight used by the path-traced target. Therefore noisy SSR, recurrent
history, and GT all represent primary indirect-specular contribution rather
than an unweighted hit color. `metadata.json` records
`ssr_generator = "ggx_vndf_stochastic_1spp"` and the exact per-frame
`stochastic_seed`. It also records `ssr_rays_per_pixel = 1`,
`ssr_importance_sampling = "ggx_vndf"`, and
`ssr_delta_roughness_threshold = 0.01`, and
`ssr_radiance_contract = "primary_indirect_specular_contribution"` so captures
can be audited without inferring their sampling contract from filenames.
Roughness values at or below `0.01` use a delta-mirror compatibility path in
both realtime SSR and GT. This removes meaningless stochastic and ray-start
jitter from near-perfect-mirror diagnostics.

The editor's `Reflection Display Intensity` and `Composite Ground Truth Reference`
controls are display-only diagnostics. They scale or replace the reflection used
by the final on-screen composite, but do not modify stochastic SSR tensors,
temporal history, ground-truth accumulation, or exported training data. Keep the
intensity at `1.0x` when comparing physical brightness. The UI permits up to
`64.0x` for visibility diagnosis and art-directed presentation; this gain remains
strictly downstream of the physical SSR or neural output.

`Composite Accumulated 1spp Reference` forms an independent FP32 running average
of the raw stochastic SSR contribution, including zero contribution on ray
misses. It is intended to verify Monte Carlo convergence before training. Camera,
scene, resolution, or relevant SSR parameter changes reset the average. Temporal
AA and sequence capture suspend it. The target-frame limit only stops further
updates. It does not replace either recurrent history tensor. Normal production
exports omit it; radiance-decomposition exports include the FP32 running mean
when accumulation is enabled, solely for expected-value comparison.

The realtime path can additionally use `Hi-Z Ray Traversal`, `Spatial Ray
Reuse`, and `Temporal Ray Reuse`. Hi-Z builds a separate nearest-depth pyramid
for reverse-Z SSR; the existing farthest-depth culling pyramid is left intact.
An unresolved Hi-Z ray currently falls back to the linear marcher so enabling
the acceleration structure cannot remove a reflection. This correctness guard
may reduce the expected Hi-Z speedup until all traversal miss cases are fixed.
The reuse pass applies depth/normal/roughness-compatible neighborhood reuse and
geometry-validated temporal reprojection to the final display. This is a biased
low-variance realtime preview/baseline, not a replacement for the paper's neural
reconstruction. Raw `ssr_radiance`, hit/lobe features, recurrent reprojection
inputs, and exports remain the original one-ray samples. New metadata records
`ssr_traversal` so Hi-Z and legacy linear-march captures can be audited.

`Force Ground Enable SSR` bypasses the normal metallic/roughness eligibility
test for upward-facing pixels; it does not make the material metallic. Ground
classification uses the normal-mapped GBuffer normal and the configurable
`Ground Normal Y Threshold` (default `0.9`). `Ground Roughness Override = -1`
uses the material roughness, while `0.05`-`0.10` provides a temporary
mirror-like tracing/GT test without editing the source scene. Automatic dataset
roughness randomization may replace this value during capture and restores `-1`
after the capture workflow.
Because normal maps tilt the shading normal away from world up, a threshold of
about `0.5`-`0.7` is more suitable when the entire Sponza floor must receive the
override. This threshold is a diagnostic heuristic, not a geometric ground ID.

Exports without `ssr_radiance_contract` contain the legacy unweighted hit
radiance. They remain structurally readable for inspection, but must not be
mixed into training with contribution-space captures or used as supervision
against the current indirect-specular GT. `SsrSequenceDataset` rejects these
legacy sequences with an explicit re-export error.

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

Use `SsrSequenceDataset` below for paper-equivalent recurrent clips and
feedback from previous network outputs.

## Baseline model

`model.py` provides a five-level shared-encoder U-Net:

- 15 input channels;
- two `3x3 Conv + GroupNorm + SiLU` operations per feature block;
- stride-2 convolutional downsampling;
- bilinear upsampling and skip concatenation;
- 3-channel sigmoid output in Reinhard LDR space.

This model verifies the data and optimization pipeline and later serves as the
structural starting point for the compact student.

## Versioned Teacher and Student architectures

Checkpoints record `architecture=legacy|paper`. Unversioned checkpoints are
loaded as `legacy`, so existing trained weights remain compatible.

`PaperTeacherSsrUNet` implements the public five-level Teacher specification:

- a 9-channel radiance/history stream containing noisy SSR and both warped
  historical predictions;
- a separate 6-channel auxiliary stream containing projected lobe, edge
  factor, and normalized hit distance;
- MobileNet-style depthwise `3x3` plus pointwise `1x1` blocks and average-pool
  downsampling in both encoders;
- one `1x1` feature-fusion block at every scale;
- a three-branch ASPP bottleneck;
- bilinear upsampling, additive U-Net skips, and a 3-channel sigmoid output;
- `forward_with_features()` returning both the image and final decoder feature
  `Z_T` required by the later distillation loss.

The published channel rule is `4s, 8s, 16s, 32s, 64s`: Teacher `s=16` gives
`64, 128, 256, 512, 1024`, and Student `s=2` gives `8, 16, 32, 64, 128`.
The implemented models contain 11.26M and 0.129M parameters, respectively,
close to the reported 10.51M and 0.12M. The paper does not disclose
normalization, activation, exact encoder dilation, or ASPP branch rates; the
recorded defaults are no normalization, ReLU, encoder dilation 2, and ASPP
rates 1/2/4. These are explicit reproduction choices, not author-confirmed
details. Run `profile_model.py --architecture paper` to record parameter and
convolution-operation estimates.

`PaperStudentSsrUNet` uses the same decoder pattern and recurrent feedback but
replaces the Teacher's dual encoder with one shared 15-channel encoder.
`forward_with_features()` exposes the final decoder feature `Z_S`.

The old GroupNorm/SiLU, stride-convolution, concatenated-skip models remain
available as `--architecture legacy`. They are retained for checkpoint
compatibility and must not be described as the paper-exact configuration.

`StudentFeatureAlignment` implements the learnable linear `T_align` as a
per-pixel `1x1` convolution from `Z_S` channels to `Z_T` channels. It exists
only during distillation and is not part of Student inference.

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
input without treating the exported renderer-history colors as network feedback.
`build_recurrent_input()` implements this operation with
`grid_sample(..., align_corners=False)`.

`SsrFrameDataset` still discovers frame directories recursively and remains
available for independent-frame baseline experiments.

## Masked losses

`losses.py` provides `masked_l1_loss()` and `MaskedL1Loss`. The loss averages
absolute RGB error only over pixels selected by the ground-truth reflection
mask. An empty-mask crop returns a differentiable zero instead of NaN.

It also provides `temporal_smape_loss()` and `TemporalSmapeLoss` for recurrent
clips in `[B,T,C,H,W]` layout. The loss compares adjacent-frame prediction
deltas against adjacent-frame GT deltas using symmetric percentage error. A
pixel contributes only when both frames belong to the reflection mask. The
default denominator epsilon is `0.001`.

The paper spatial objective is implemented by `PaperSpatialLoss`:

```text
spatial = 0.9 * masked_MS-SSIM + 0.1 * masked_VGG19
```

MS-SSIM uses five scales, an `11x11` Gaussian window, and the standard
`[0.0448, 0.2856, 0.3001, 0.2363, 0.1333]` scale weights. VGG perceptual loss
uses frozen official ImageNet VGG19 features from `relu1_2`, `relu2_2`,
`relu3_4`, and `relu4_4`. The paper does not specify its exact VGG layers, so
these commonly used layers are an explicit implementation choice. No
`torchvision` installation is required.

For controlled ablations, `train_teacher.py --masked-l1-weight Wrgb` and
`--masked-chroma-weight Wc` blend RGB and opponent-chroma reconstruction into
the paper spatial objective:

```text
Co = 0.5 * (R - B)
Cg = 0.5 * G - 0.25 * (R + B)
spatial = (1 - Wrgb - Wc) * paper_spatial
        + Wrgb * masked_RGB_L1
        + Wc * masked_L1(Co, Cg)
```

Equal RGB luminance changes produce zero opponent-chroma loss, so it directly
penalizes hue/saturation collapse without asking the model to brighten the
pixel. Both weights default to zero and must sum to at most one, so published-
loss behavior is unchanged. These options are only valid with
`--spatial-loss paper`. For color-focused fine-tuning,
`--target-chroma-gain G` changes the chroma term's per-pixel weight to
`1 + G * length(Co,Cg)` using the GT chroma and normalizes by the total weight.
This emphasizes saturated reflections without changing the average loss scale;
the default gain is zero.

`--masked-chroma-direction-weight Whue` adds a target-chroma-weighted angular
loss between predicted and GT `(Co,Cg)` vectors. Unlike chroma magnitude, this
term distinguishes red from green/blue and explicitly penalizes a single
dataset-average hue. Nearly neutral GT pixels are excluded because their hue is
undefined. The smoothed vector norm remains finite when predicted chroma is
exactly zero, including under AMP. `Wrgb + Wc + Whue` must not exceed one.

Energy-stratified crop sampling also accepts
`--high-chroma-crop-probability`. A high-chroma crop maximizes masked mean GT
opponent-chroma magnitude, complementing high-energy crops that only maximize
luminance. The default probability is zero for checkpoint compatibility. A
conservative color fine-tune distribution is mask/high-energy/high-chroma/dark
= `0.45/0.25/0.20/0.10`.

`--output-mode residual` is a separate
engineering experiment: its output head is initialized to zero and predicts a
bounded correction to the current raw SSR RGB. The default `direct` mode keeps
the paper-style sigmoid prediction. Checkpoints record both choices; resume
rejects an output-mode mismatch, and the evaluator reconstructs the recorded
mode automatically. Older checkpoints are treated as `direct` with no added
RGB or chroma loss.

Teacher evaluation reports hue-specific diagnostics in addition to the older
chroma magnitude retention: `prediction_target_hue_cosine` measures per-pixel
hue direction agreement, `prediction_hue_concentration` detects collapse toward
one hue, and `raw_color_evidence_fraction` / `raw_supported_target_hue_cosine`
separate sparse input coverage from the correctness of available raw color.

Recommended short color fine-tune from the current chroma Teacher:

```powershell
python tools/ssr_training/train_teacher.py `
    D:\Datasets\MoerSSR\v2\pilot_train `
    --validation-root D:\Datasets\MoerSSR\v2\pilot_validation `
    --output-directory D:\Datasets\MoerSSR\models\teacher_v2_base32_chroma_focus `
    --resume D:\Datasets\MoerSSR\models\teacher_v2_base32_chroma\teacher_best.pt `
    --epochs 144 --base-channels 32 --clip-length 10 --crop-size 256 `
    --deployment-scale-probability 0.5 --deployment-scale-factor 4 `
    --mask-crop-probability 0.45 --high-energy-crop-probability 0.25 `
    --high-chroma-crop-probability 0.20 --dark-crop-probability 0.10 `
    --masked-l1-weight 0.05 --masked-chroma-weight 0.15 `
    --target-chroma-gain 4 --learning-rate 1e-5 `
    --num-workers 4 --amp --device cuda
```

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

## Recurrent sequence overfit

`train_sequence_overfit.py` verifies the complete recurrent feedback loop on
one exported sequence. The local first frame starts with zero history. Every
later frame warps the preceding network prediction using both reprojection
grids. The prediction is not detached, so the sequence loss backpropagates
through the complete clip.

The default command selects the newest sequence containing reprojection maps,
uses all of its frames, and optimizes:

```text
spatial = 0.9 * masked_MS-SSIM + 0.1 * masked_VGG19
total   = 0.9 * spatial + 0.1 * temporal_SMAPE
```

Both `0.9 / 0.1` pairs and the temporal epsilon match the paper. On first use,
the official VGG19 checkpoint is cached in PyTorch's persistent hub cache, so
`just clean` does not remove it. The loader verifies its SHA-256 hash, removes
a corrupt cached file, and retries one interrupted download. Use
`--vgg-download-directory PATH` to select another persistent cache or
`--vgg-weights PATH` to load an existing torchvision-compatible checkpoint.

```powershell
python tools/ssr_training/train_sequence_overfit.py
```

To test a specific three-frame sequence:

```powershell
python tools/ssr_training/train_sequence_overfit.py `
    target/bin/Debug/saved/ssr_dataset/sequence_1785467344629 `
    --steps 1000 `
    --crop-size 256 `
    --base-channels 16 `
    --spatial-loss paper `
    --ms-ssim-weight 0.9 `
    --vgg-weight 0.1 `
    --spatial-weight 0.9 `
    --temporal-weight 0.1 `
    --temporal-epsilon 0.001 `
    --device cuda
```

Train or overfit the full-width dual-stream teacher by selecting
`--model teacher`. Its default base width becomes 64 when `--base-channels` is
omitted:

```powershell
python tools/ssr_training/train_sequence_overfit.py `
    SEQUENCE_DIRECTORY `
    --model teacher `
    --clip-length 10 `
    --crop-size 256 `
    --spatial-loss paper `
    --device cuda
```

Use `--base-channels 4` or `8` only for fast architecture and gradient checks.
These reduced models are not the full paper teacher.

For a fast pipeline or gradient check without VGG19, select the previous
masked-L1 proxy:

```powershell
python tools/ssr_training/train_sequence_overfit.py `
    SEQUENCE_DIRECTORY `
    --spatial-loss l1
```

For a longer exported sequence, select a contiguous 10-frame clip with
`--clip-length 10 --clip-index N`. The output directory contains:

- `baseline_unet_sequence_overfit.pt` or
  `teacher_unet_sequence_overfit.pt`;
- `training_log.json` with total and per-frame losses;
- `preview_initial/frame_NNNN.png`;
- `preview_final/frame_NNNN.png`.

Each frame preview includes noisy SSR, both dynamically generated feedback
images, GT, prediction, masked prediction, absolute error, and reflection
mask. Both the shared baseline and dual-stream teacher can use the paper's
complete reconstruction losses. Student feature alignment and knowledge
distillation remain separate subsequent stages.

## Multi-sequence teacher training

`train_teacher.py` is the full training entry point for the dual-stream
teacher. It discovers every sequence containing both reprojection maps,
constructs overlapping 10-frame clips, and randomly selects a new mask-rich
crop whenever a training clip is revisited.

Training defaults to hierarchical scene/path-balanced sequence sampling. The
top-level directory below the dataset root is the scene, and the next directory
is the camera path. Sampling first equalizes scenes, then paths inside each
scene, then clips inside each path. This prevents newly captured variants of a
single path from suppressing the other views. Use `scene-balanced` for the
previous inverse-scene-frequency behavior or `shuffle` for uniform clips.

Training crops default to energy-stratified selection: 60% ordinary mask-rich
crops, 30% candidates with high masked Reinhard-domain GT luminance, and 10%
dark-target candidates. This keeps useful reflection structures from being
overwhelmed by large low-energy masks while retaining dark examples that teach
the network not to invent reflection energy. Validation always uses the
deterministic ordinary mask crop. The probabilities can be changed with
`--mask-crop-probability`, `--high-energy-crop-probability`, and
`--dark-crop-probability`; use `--crop-sampling mask` for the original behavior.
Every epoch records and prints the actual scene and crop-category counts.

The deployment model sees a full scene reduced by four pixels per output
pixel, while the original training crops see native-resolution texture detail.
Use `--deployment-scale-probability 0.5 --deployment-scale-factor 4` to mix
both distributions. A scaled sample first selects a `1024x1024` recurrent
source region, then produces the normal `256x256` network tensors: current
features, reprojection grids, masks, and validity use the runtime's nearest
sampling contract, while GT radiance uses area filtering. The same fixed mix
is used for validation, and epoch logs report native/scaled sample counts.

The same augmentation is applied to every frame in a clip. Rotations and
flips also transform the glossy-lobe direction vectors, both reprojection UV
fields, and their validity masks, preserving recurrent sampling exactly.

```powershell
python tools/ssr_training/train_teacher.py `
    target/bin/Debug/saved/ssr_dataset `
    --architecture paper `
    --normalization none `
    --epochs 100 `
    --clip-length 10 `
    --crop-size 256 `
    --base-channels 64 `
    --batch-size 1 `
    --num-workers 4 `
    --amp `
    --device cuda
```

For the current multi-scene pilot, the new sampling defaults can be written
explicitly as:

```powershell
python tools/ssr_training/train_teacher.py `
    D:\Datasets\MoerSSR\v2\pilot_train `
    --validation-root D:\Datasets\MoerSSR\v2\pilot_validation `
    --sequence-sampling scene-path-balanced `
    --crop-sampling energy-stratified `
    --mask-crop-probability 0.6 `
    --high-energy-crop-probability 0.3 `
    --dark-crop-probability 0.1 `
    --device cuda
```

An example loss/output ablation can add either of these arguments while
leaving every other option and the random seed fixed:

```powershell
# Paper objective plus 10% masked L1 (experimental)
--masked-l1-weight 0.1

# Zero-initialized correction to raw SSR (experimental)
--output-mode residual
```

For the observed failure where structure is reconstructed but color and
energy collapse, use the conservative combined correction below. It is an
explicit deployment ablation, not the unchanged paper baseline:

```powershell
--deployment-scale-probability 0.5 `
--deployment-scale-factor 4 `
--masked-l1-weight 0.05 `
--masked-chroma-weight 0.10
```

When resuming with a changed loss or deployment-scale validation contract,
the trainer automatically resets the incomparable old best score. The
requested learning rate and weight decay also override values restored from
the old optimizer checkpoint.

Do not compare the checkpoint `best_validation_loss` across different loss
mixtures. Run `evaluate_teacher.py` on the same held-out set and compare its
common `prediction_masked_l1`, luminance/chroma retention, and luminance/path
buckets instead. Force native and deployment distributions separately with
`--deployment-scale-probability 0` and `1`, respectively.

Defaults follow the published training setup where specified: 100 epochs,
10-frame clips, `256x256` random crops, AdamW, and learning rate `1e-4`.
With `--amp`, network and VGG operations use float16 where supported, while
the numerically sensitive masked MS-SSIM reduction remains in float32. The
trainer stops immediately and identifies the offending sequence if any loss
component becomes NaN or infinite. Initial GradScaler calibration overflows
are reported separately and their optimizer steps are skipped automatically.
Rotation and horizontal/vertical flipping are enabled by default. The paper
uses the first 450 and final 50 frames of each 500-frame scene sequence. Since
MoerEngine commonly exports many shorter sequence directories, this trainer
instead performs a deterministic 9:1 split by sequence directory, preventing
overlapping clips from crossing the split. Supply `--validation-root` for a
fully independent validation dataset. A single-sequence run reuses that
sequence for validation and prints a warning; this mode is only for pipeline
checks.

The output directory contains:

- `training_config.json`: resolved configuration and sequence split;
- `metrics.jsonl`: one train/validation record per epoch;
- `teacher_latest.pt`: most recent resumable checkpoint;
- `teacher_best.pt`: checkpoint with the lowest validation loss.

On CUDA, every epoch record and console summary also reports peak allocated
and reserved VRAM. Use the reserved value when deciding whether a model and
batch size leave enough headroom for a long training run.

Resume after interruption with the same architectural and dataset arguments:

```powershell
python tools/ssr_training/train_teacher.py `
    DATASET_ROOT `
    --epochs 100 `
    --resume target/ssr_teacher_training/teacher_latest.pt `
    --amp `
    --device cuda
```

The checkpoint restores the model, AdamW optimizer, AMP scaler, epoch/global
step, and random states used for shuffling, augmentation, and main-process
crop selection. Use `--steps-per-epoch` and `--validation-steps` for quick
pipeline checks; zero means consume the complete loader.

## Student distillation training

`train_student.py` freezes a trained Teacher and trains the recurrent Student
with both GT and the paper's image/hidden-feature knowledge distillation:

```text
L_gt = 0.9 * L_spatial(Student, GT) + 0.1 * L_temporal(Student, GT)
L_kd = L_spatial(Student, Teacher) + feature_weight * masked_L2(T_align(Z_S), Z_T)
L_total = gt_weight * L_gt + kd_weight * L_kd
```

The paper defines `L_kd` but does not state the relative weights when combining
it with the GT spatiotemporal objective. The explicit defaults are therefore
`gt_weight=1`, `kd_weight=1`, and `feature_weight=1`. The frozen Teacher sees
the exact recurrent input assembled from the Student's previous prediction;
this aligns both latent fields while training on the Student's inference-time
history distribution.

```powershell
python tools/ssr_training/train_student.py `
    D:\Datasets\MoerSSR\v2\pilot_train `
    --teacher-checkpoint D:\Datasets\MoerSSR\models\teacher_multiscene_v2_color_960\teacher_best.pt `
    --validation-root D:\Datasets\MoerSSR\v2\pilot_validation `
    --output-directory D:\Datasets\MoerSSR\models\student_multiscene_v2_color_960 `
    --epochs 400 `
    --clip-length 10 `
    --crop-size 256 `
    --deployment-scale-probability 1 `
    --deployment-scale-factor 2 `
    --sequence-sampling scene-path-balanced `
    --crop-sampling energy-stratified `
    --mask-crop-probability 0.45 `
    --high-energy-crop-probability 0.25 `
    --high-chroma-crop-probability 0.20 `
    --dark-crop-probability 0.10 `
    --architecture paper `
    --normalization none `
    --base-channels 8 `
    --masked-l1-weight 0.15 `
    --masked-chroma-weight 0.10 `
    --masked-chroma-direction-weight 0.05 `
    --target-chroma-gain 4 `
    --spatial-weight 0.9 `
    --temporal-weight 0.1 `
    --history-dropout-probability 0.05 `
    --gt-weight 1 `
    --kd-weight 1 `
    --feature-weight 1 `
    --batch-size 1 `
    --num-workers 4 `
    --amp `
    --device cuda
```

For a fixed 960x540 deployment model trained from 1920x1080 captures, use
`--deployment-scale-probability 1 --deployment-scale-factor 2`. Student and
Teacher then observe the same runtime downsampling contract. High-chroma crop
sampling and the three masked color losses are shared with Teacher training so
distillation does not silently return to the old native-crop, luminance-heavy
distribution. Optional history dropout applies to both the Student and frozen
Teacher input for that frame; validation always keeps recurrence intact.

The best checkpoint is selected by validation `L_gt`, not the KD training
objective, so Student checkpoints remain comparable using the held-out GT.
`student_latest.pt` restores Student, `T_align`, AdamW, AMP scaler, sampler,
augmentation, and crop RNG state. Resume requires the same Teacher checkpoint.

To run a controlled low-learning-rate fine-tune from the best Student without
restoring the old AdamW moments or epoch/best-metric state, use
`--initialize-from student_best.pt` and write to a new output directory. This
is intentionally different from `--resume`, which is only for continuing an
interrupted run exactly.
Set `--feature-weight 0` for output-only KD. Set `--kd-weight 0` for the direct
Student ablation; this fast path skips all Teacher forward passes rather than
computing discarded guidance.

The paper objective does not include a per-channel reconstruction term, so
`--masked-l1-weight` defaults to `0`. If a trained model preserves reflection
structure but collapses RGB variation or radiance, use `0.05` as a controlled
diagnostic/fine-tuning blend. This matches the Teacher option: the resulting
spatial loss is `0.95 * L_paper + 0.05 * masked_L1`. Keep the zero-weight run
as the paper baseline and report the L1-assisted run as an ablation.

## Teacher and Student evaluation

Use `evaluate_teacher.py` to evaluate either checkpoint type on a held-out dataset with
the same deterministic crop, recurrent reprojection, loss configuration, and
Reinhard-domain inputs used during training:

```powershell
python tools/ssr_training/evaluate_teacher.py `
    D:\Datasets\MoerSSR\models\teacher_v1\teacher_best.pt `
    D:\Datasets\MoerSSR\v1\validation `
    --amp `
    --device cuda `
    --output-directory D:\Datasets\MoerSSR\models\teacher_v1\evaluation
```

The evaluator processes every validation clip unless `--maximum-clips` is
specified. It writes:

- `summary.json`: overall and per-sequence loss statistics;
- `clips.jsonl`: crop, source frames, timings, and metrics for every clip;
- `previews/`: noisy SSR, recurrent feedback, GT, prediction, error, and mask
comparison sheets for the first three clips by default.

`summary.json` also reports per-scene and per-camera-path metrics, masked target
luminance buckets (`dark`, `medium`, and `bright`), recurrent frame-position
buckets (`initial`, `middle`, and `late`), the ten highest-error sequences, and
the ten sequences with the largest regression relative to raw SSR. The default
Reinhard-domain luminance thresholds are `0.05` and `0.20`; override them with
`--dark-luminance-threshold` and `--bright-luminance-threshold` when auditing a
different radiance distribution.

In addition to the paper spatial and temporal losses, evaluation reports
masked L1 for both the network prediction and raw noisy SSR. The
`masked_l1_improvement_ratio` is positive only when the Teacher improves on
the renderer input. Training-sequence overlap is detected and reported so a
training-set score is not mistaken for independent validation performance.

## Teacher color and history diagnostics

`diagnose_teacher_color.py` is a read-only diagnostic for color collapse. It
runs the same deterministic clip with normal recurrent feedback, both histories
cleared, either history cleared, a stale first-frame prediction, and a prediction
from another sequence. It reports masked prediction-to-GT L1,
prediction-to-history L1 on valid history pixels, luminance/chroma retention,
hue cosine, and hue concentration per frame and in aggregate.

The same command also replaces only the first frame's current radiance with
pure red, green, and blue fields at several Reinhard-domain energy levels. It
records output RGB/chroma and activations immediately before and after the first
radiance-stream GroupNorm. Geometry and history remain identical, so this probe
separates RGB/energy sensitivity from temporal feedback.

```powershell
python tools/ssr_training/diagnose_teacher_color.py `
    D:\Datasets\MoerSSR\models\teacher_sponza_only_base32\teacher_best.pt `
    D:\Datasets\MoerSSR\v2\pilot_validation\sponza `
    --maximum-clips 1 `
    --device cuda
```

For an isolated Sponza reproduction, point both roots at the Sponza subsets:

```powershell
python tools/ssr_training/train_teacher.py `
    D:\Datasets\MoerSSR\v2\pilot_train\sponza `
    --validation-root D:\Datasets\MoerSSR\v2\pilot_validation\sponza `
    --output-directory target\ssr_teacher_sponza_paper `
    --architecture paper `
    --normalization none `
    --base-channels 64 `
    --epochs 100 --clip-length 10 --crop-size 256 `
    --spatial-loss paper --amp --device cuda
```

The equivalent complete Windows workflow is packaged as
`train_sponza_paper_full.ps1`. It consumes every training and validation clip,
automatically resumes `teacher_latest.pt`, and evaluates `teacher_best.pt` when
training finishes.

The default output is `<checkpoint-directory>/color_diagnostics/summary.json`.
Use `--clip-index N` to reproduce a particular deterministic clip and
`--output PATH` to keep multiple controlled runs side by side.

## Export the Student to ONNX

`export_student_onnx.py` exports only the compact Student inference network.
The distillation-only feature alignment layer and Teacher are deliberately
excluded. The current MoerEngine TensorRT path allocates static buffers, so an
export has one fixed inference resolution. The runtime can upscale a smaller
model with the same aspect ratio:

```powershell
python tools/ssr_training/export_student_onnx.py `
    D:\Datasets\MoerSSR\models\student_v2_base16_kd\student_best.pt `
    target\ssr_deployment\student_1280x720.onnx `
    --height 720 `
    --width 1280 `
    --device cuda
```

Install `onnx` and `onnxruntime` in the training environment before export.
The exporter checks the ONNX graph and compares ONNX Runtime against PyTorch
on zero and representative signed-lobe inputs. It fails when the maximum
absolute error exceeds `5e-4`; the formal epoch-192 export measured `2.01e-4`
maximum and `1.40e-6` mean error on the more sensitive zero-input case.
`--skip-runtime-validation` exists only for
environments where ONNX Runtime cannot be installed; such an artifact should
not be used as the final deployment model.

Alongside the model it writes `<model>.onnx.json`, recording checkpoint/model
hashes, epoch, fixed tensor shapes, all 15 channel names, and the recurrent
history and Reinhard contracts. The input is float32 `NCHW [1,15,H,W]`; the
output is float32 `NCHW [1,3,H,W]` in Reinhard LDR. Runtime integration must
warp the previous Student prediction into the two history triplets and decode
the final contribution with `ldr / max(1 - ldr, epsilon)` before HDR composite.

## Run the Student in MoerEngine

The raster renderer's optional CUDA/TensorRT path now implements that runtime
contract. Export a fixed-shape model at the render aspect ratio and place it
at the fixed asset path. Quarter-resolution inference is the recommended first
deployment point because it is closer to the 256-pixel training crops and to
the paper's mobile-performance objective:

```powershell
python tools/ssr_training/export_student_onnx.py `
    D:\Datasets\MoerSSR\models\student_v2_base16_kd\student_best.pt `
    asset\ai\onnx_models\neural_ssr_student.onnx `
    --height 270 `
    --width 480 `
    --device cpu `
    --absolute-tolerance 0.0006
```

The example has the same 16:9 aspect ratio as the default `1920x1080` values
in `MoerEngine.toml`. The runtime center-samples full-resolution features into
the model and upscales its prediction before full-resolution reprojection and
HDR composite. A model may not exceed the render size and its aspect ratio
must be within 1%; otherwise the renderer falls back to raw SSR. Configure
`EnableFeatures.cmake` with `WITH_CUDA ON` and matching CUDA, LibTorch, and
TensorRT installations as described in `docs/BUILD.md`, then regenerate and
build the engine. TensorRT compiles the ONNX model on first activation and
caches the resulting engine under `asset/ai/tensorrt_cache`; this can take
several minutes.

In the editor, enable realtime SSR and then `Enable Neural SSR (TensorRT)`.
Use `Neural Model` to switch between the distilled Student and the Sponza
paper Teacher. The Teacher asset is exported as
`asset/ai/onnx_models/neural_ssr_teacher_color_960x540.onnx`, with
`neural_ssr_teacher_960x540.onnx` retained as the automatic baseline fallback;
changing the selection resets recurrent history and builds or loads the
corresponding TensorRT cache.
Use `Neural View -> Prediction Raw (evaluation LDR)` to present the network
tensor directly after the HDR postprocess chain. This view uses the same
`clamp(prediction, 0, 1)` display contract as the Python evaluation previews
and is unaffected by reflection display intensity, scene compositing, bloom,
or tonemapping. `Prediction Masked` additionally clears pixels outside the SSR
lobe mask.

`Export Neural Snapshot` writes the actual FP16 TensorRT input/output at model
resolution, the full-resolution 1spp SSR and scene input, raw and masked
Teacher LDR previews, inverse-Reinhard Teacher HDR, pre-tonemap neural
composite, and GT when it is ready. Per-channel input ranges are recorded in
metadata below
`saved/ssr_neural_snapshots/<model>_<frame>/`. Wait until recurrent history is
reported as valid before exporting. FP16 binaries retain renderer/TensorRT
values exactly; derived HDR reflection/composite binaries use HWC RGBA float32.
The status line reports missing models, shape mismatches, initialization, or a
valid recurrent history. `Reload Neural Model` discards both the TensorRT model
and recurrent history. Neural inference is deliberately paused for sequence
capture, one-frame dataset export, and radiance diagnostics, so existing raw
1spp tensors and dataset contracts are unchanged. GT, SSR debug views, and the
accumulated 1spp reference also retain display priority over the neural
composite.

The runtime packs FP16 NCHW channels in the same order as
`INPUT_CHANNEL_NAMES`, Reinhard-encodes only current HDR radiance, and feeds
the previous Reinhard-LDR Student prediction through the existing glossy and
geometry reprojection paths. The final shader applies inverse Reinhard before
adding the upscaled prediction to the pre-SSR HDR image. This first integration
is FP16, NVIDIA-only, and intentionally uses a synchronous
Vulkan/CUDA handoff for correctness; INT8, dynamic shapes, asynchronous
overlap, learned upsampling, and mobile deployment remain future work.

## Sponza color-fidelity 960x540 Teacher

`train_sponza_color_960.ps1` trains the paper base-64 Teacher with 2x
deployment-scale simulation, energy/chroma-stratified crops, RGB/chroma/hue
constraints, and recurrent-history dropout. Checkpoints live under
`D:/Datasets/MoerSSR/models` so engine cleanup cannot remove them. After
training, the script evaluates the best checkpoint and exports the fixed
`[1,15,540,960] -> [1,3,540,960]` ONNX automatically:

```powershell
powershell -ExecutionPolicy Bypass -File `
    tools/ssr_training/train_sponza_color_960.ps1
```

The script resumes `teacher_latest.pt` by default. Pass `-NoResume` only when
an intentionally fresh run is required.
