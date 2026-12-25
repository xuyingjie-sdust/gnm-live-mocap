# Packaging script for standalone Windows one-click distribution (.exe)
# Usage: .\scripts\build_exe.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$ParentVenv = Join-Path (Split-Path -Parent $Root) ".venv\Scripts\python.exe"
$LocalVenv = Join-Path $Root ".venv\Scripts\python.exe"
$Python = if (Test-Path $LocalVenv) { $LocalVenv } elseif (Test-Path $ParentVenv) { $ParentVenv } else { "python" }

Write-Host "[Build] Checking PyInstaller..."
& $Python -c "import PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[Build] Installing PyInstaller..."
    & $Python -m pip install pyinstaller
}

$DxcPath = & $Python -c "import importlib.util, pathlib; p = pathlib.Path(importlib.util.find_spec('mediapipe').submodule_search_locations[0]) / 'tasks' / 'c' / 'dxcompiler.dll'; print(p if p.exists() else '')"
$AddBinaryArgs = @()
if ($DxcPath) {
    Write-Host "[Build] Bundling dxcompiler.dll from: $DxcPath"
    $AddBinaryArgs += "--add-binary=$DxcPath;."
}

Push-Location $Root
try {
    & $Python -m PyInstaller `
        --noconfirm `
        --clean `
        --windowed `
        --name "GNM-Live-Mocap" `
        --collect-all gnm `
        --collect-all mediapipe `
        --collect-all ai_edge_litert `
        @AddBinaryArgs `
        gnm_live/cli.py
    Write-Host "[Build] Done! Output in: $Root\dist\GNM-Live-Mocap\"
} finally {
    Pop-Location
}
