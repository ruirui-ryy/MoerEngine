[CmdletBinding()]
param(
    [string]$Python = "D:\Software\anaconda\envs\gaussian-splatting\python.exe",
    [string]$TrainingRoot = "D:\Datasets\MoerSSR\v2\pilot_train\sponza",
    [string]$ValidationRoot = "D:\Datasets\MoerSSR\v2\pilot_validation\sponza",
    [string]$OutputDirectory = "D:\Datasets\MoerSSR\models\teacher_sponza_paper_color_960",
    [string]$OnnxOutput = "asset\ai\onnx_models\neural_ssr_teacher_color_960x540.onnx",
    [int]$Epochs = 150,
    [int]$Workers = 4,
    [switch]$NoResume
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

foreach ($path in @($Python, $TrainingRoot, $ValidationRoot)) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Required path not found: $path"
    }
}
if ($Epochs -le 0) {
    throw "Epochs must be positive."
}
if ($Workers -lt 0) {
    throw "Workers must be non-negative."
}

$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..\..")).Path
$trainer = Join-Path $PSScriptRoot "train_teacher.py"
$evaluator = Join-Path $PSScriptRoot "evaluate_teacher.py"
$exporter = Join-Path $PSScriptRoot "export_teacher_onnx.py"
$trainingRootFull = (Resolve-Path -LiteralPath $TrainingRoot).Path
$validationRootFull = (Resolve-Path -LiteralPath $ValidationRoot).Path
$outputFull = [System.IO.Path]::GetFullPath($OutputDirectory)
$onnxFull = if ([System.IO.Path]::IsPathRooted($OnnxOutput)) {
    [System.IO.Path]::GetFullPath($OnnxOutput)
}
else {
    [System.IO.Path]::GetFullPath((Join-Path $projectRoot $OnnxOutput))
}
$latestCheckpoint = Join-Path $outputFull "teacher_latest.pt"
$bestCheckpoint = Join-Path $outputFull "teacher_best.pt"
$evaluationDirectory = Join-Path $outputFull "evaluation_960_contract"

$trainArgs = @(
    "-X", "utf8",
    $trainer,
    $trainingRootFull,
    "--validation-root", $validationRootFull,
    "--output-directory", $outputFull,
    "--architecture", "paper",
    "--normalization", "none",
    "--base-channels", "64",
    "--epochs", $Epochs.ToString(),
    "--steps-per-epoch", "0",
    "--validation-steps", "0",
    "--clip-length", "10",
    "--clip-stride", "1",
    "--crop-size", "256",
    "--deployment-scale-probability", "0.5",
    "--deployment-scale-factor", "2",
    "--batch-size", "1",
    "--num-workers", $Workers.ToString(),
    "--sequence-sampling", "scene-path-balanced",
    "--crop-sampling", "energy-stratified",
    "--mask-crop-probability", "0.35",
    "--high-energy-crop-probability", "0.25",
    "--high-chroma-crop-probability", "0.30",
    "--dark-crop-probability", "0.10",
    "--learning-rate", "0.0001",
    "--weight-decay", "0.0001",
    "--gradient-clip", "1.0",
    "--spatial-loss", "paper",
    "--ms-ssim-weight", "0.9",
    "--vgg-weight", "0.1",
    "--masked-l1-weight", "0.15",
    "--masked-chroma-weight", "0.10",
    "--target-chroma-gain", "4.0",
    "--masked-chroma-direction-weight", "0.05",
    "--spatial-weight", "0.95",
    "--temporal-weight", "0.05",
    "--temporal-epsilon", "0.001",
    "--history-dropout-probability", "0.15",
    "--checkpoint-every", "1",
    "--seed", "7",
    "--amp",
    "--device", "cuda"
)

if ((-not $NoResume) -and (Test-Path -LiteralPath $latestCheckpoint -PathType Leaf)) {
    Write-Host "Resuming color-fidelity Teacher from $latestCheckpoint"
    $trainArgs += @("--resume", $latestCheckpoint)
}
else {
    Write-Host "Starting a new color-fidelity paper Teacher training run."
}

Push-Location $projectRoot
try {
    & $Python @trainArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Teacher training failed with exit code $LASTEXITCODE."
    }
    if (-not (Test-Path -LiteralPath $bestCheckpoint -PathType Leaf)) {
        throw "Training completed but the best checkpoint is missing: $bestCheckpoint"
    }

    & $Python -X utf8 $evaluator `
        $bestCheckpoint `
        $validationRootFull `
        --output-directory $evaluationDirectory `
        --device cuda `
        --amp `
        --preview-clips 12 `
        --preview-frame-stride 1
    if ($LASTEXITCODE -ne 0) {
        throw "Teacher evaluation failed with exit code $LASTEXITCODE."
    }

    & $Python -X utf8 $exporter `
        $bestCheckpoint `
        $onnxFull `
        --height 540 `
        --width 960 `
        --device cpu `
        --absolute-tolerance 0.005
    if ($LASTEXITCODE -ne 0) {
        throw "Teacher ONNX export failed with exit code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}

Write-Host "Color-fidelity Teacher training, evaluation, and export completed."
Write-Host "Best checkpoint: $bestCheckpoint"
Write-Host "Evaluation: $evaluationDirectory"
Write-Host "ONNX: $onnxFull"
