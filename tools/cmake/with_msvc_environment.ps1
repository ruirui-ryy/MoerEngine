param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Command,

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$CommandArguments
)

$ErrorActionPreference = "Stop"

function Find-VsDevCmdFromRoot([string]$Root) {
    if ([string]::IsNullOrWhiteSpace($Root)) {
        return $null
    }
    $candidate = Join-Path $Root "Common7\Tools\VsDevCmd.bat"
    if (Test-Path -LiteralPath $candidate -PathType Leaf) {
        return (Resolve-Path -LiteralPath $candidate).Path
    }
    return $null
}

function Find-VsDevCmdFromCompiler([string]$CompilerPath) {
    if ([string]::IsNullOrWhiteSpace($CompilerPath)) {
        return $null
    }
    $cursor = Split-Path -Parent $CompilerPath
    while (-not [string]::IsNullOrWhiteSpace($cursor)) {
        $result = Find-VsDevCmdFromRoot $cursor
        if ($null -ne $result) {
            return $result
        }
        $parent = Split-Path -Parent $cursor
        if ($parent -eq $cursor) {
            break
        }
        $cursor = $parent
    }
    return $null
}

function Find-VsDevCmd {
    $result = Find-VsDevCmdFromRoot $env:VSINSTALLDIR
    if ($null -ne $result) {
        return $result
    }

    $compilerFiles = Get-ChildItem ".\build\CMakeFiles" `
        -Filter "CMakeCXXCompiler.cmake" -Recurse -ErrorAction SilentlyContinue
    foreach ($compilerFile in $compilerFiles) {
        $contents = Get-Content -LiteralPath $compilerFile.FullName -Raw
        $match = [regex]::Match(
            $contents,
            'set\(CMAKE_CXX_COMPILER\s+"([^"]+cl\.exe)"\)'
        )
        if ($match.Success) {
            $compiler = $match.Groups[1].Value -replace '/', '\'
            $result = Find-VsDevCmdFromCompiler $compiler
            if ($null -ne $result) {
                return $result
            }
        }
    }

    $cl = Get-Command "cl.exe" -ErrorAction SilentlyContinue
    if ($null -ne $cl) {
        $result = Find-VsDevCmdFromCompiler $cl.Source
        if ($null -ne $result) {
            return $result
        }
    }

    $programFilesX86 = [Environment]::GetFolderPath("ProgramFilesX86")
    $vswhere = Join-Path $programFilesX86 `
        "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
        $installation = & $vswhere -latest -products * `
            -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
            -property installationPath
        $result = Find-VsDevCmdFromRoot $installation
        if ($null -ne $result) {
            return $result
        }
    }

    throw "Visual Studio C++ developer environment was not found."
}

$vsDevCmd = Find-VsDevCmd
$environmentCommand = `
    "`"$vsDevCmd`" -no_logo -arch=x64 -host_arch=x64 >nul && set"
$environmentLines = & $env:ComSpec /d /s /c $environmentCommand
if ($LASTEXITCODE -ne 0) {
    throw "VsDevCmd.bat failed with exit code $LASTEXITCODE."
}

foreach ($line in $environmentLines) {
    $separator = $line.IndexOf('=')
    if ($separator -le 0) {
        continue
    }
    $name = $line.Substring(0, $separator)
    $value = $line.Substring($separator + 1)
    [Environment]::SetEnvironmentVariable($name, $value, "Process")
}

& $Command @CommandArguments
exit $LASTEXITCODE
