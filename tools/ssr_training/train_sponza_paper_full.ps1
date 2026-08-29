[CmdletBinding()]
param(
    [string]$Python = "D:\Software\anaconda\envs\3dgs\python.exe",
    [string]$TrainingRoot = "D:\Datasets\MoerSSR\v2\pilot_train\sponza",
    [string]$ValidationRoot = "D:\Datasets\MoerSSR\v2\pilot_validation\sponza",
    [string]$OutputDirectory = "target\ssr_teacher_sponza_paper_full",
    [int]$Epochs = 100,
    [int]$Workers = 4,
    [switch]$NoResume
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python executable not found: $Python"
}
if (-not (Test-Path -LiteralPath $TrainingRoot -PathType Container)) {
    throw "Sponza training dataset not found: $TrainingRoot"
}
if (-not (Test-Path -LiteralPath $ValidationRoot -PathType Container)) {
    throw "Sponza validation dataset not found: $ValidationRoot"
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
$trainingRootFull = (Resolve-Path -LiteralPath $TrainingRoot).Path
$validationRootFull = (Resolve-Path -LiteralPath $ValidationRoot).Path

if ([System.IO.Path]::IsPathRooted($OutputDirectory)) {
    $outputFull = [System.IO.Path]::GetFullPath($OutputDirectory)
}
else {
    $outputFull = [System.IO.Path]::GetFullPath((Join-Path $projectRoot $OutputDirectory))
}

$latestCheckpoint = Join-Path $outputFull "teacher_latest.pt"
$bestCheckpoint = Join-Path $outputFull "teacher_best.pt"
$evaluationDirectory = Join-Path $outputFull "evaluation"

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
    "--batch-size", "1",
    "--num-workers", $Workers.ToString(),
    "--sequence-sampling", "scene-path-balanced",
    "--crop-sampling", "mask",
    "--learning-rate", "0.0001",
    "--weight-decay", "0.0001",
    "--gradient-clip", "1.0",
    "--spatial-loss", "paper",
    "--ms-ssim-weight", "0.9",
    "--vgg-weight", "0.1",
    "--spatial-weight", "0.9",
    "--temporal-weight", "0.1",
    "--temporal-epsilon", "0.001",
    "--masked-l1-weight", "0",
    "--masked-chroma-weight", "0",
    "--masked-chroma-direction-weight", "0",
    "--deployment-scale-probability", "0",
    "--checkpoint-every", "1",
    "--seed", "7",
    "--amp",
    "--device", "cuda"
)

if ((-not $NoResume) -and (Test-Path -LiteralPath $latestCheckpoint -PathType Leaf)) {
    Write-Host "Resuming from $latestCheckpoint"
    $trainArgs += @("--resume", $latestCheckpoint)
}
else {
    Write-Host "Starting a new paper Teacher training run."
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
}
finally {
    Pop-Location
}

Write-Host "Training and evaluation completed."
Write-Host "Best checkpoint: $bestCheckpoint"
Write-Host "Evaluation: $evaluationDirectory"
