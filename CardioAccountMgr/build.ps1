[CmdletBinding()]
param([string]$Python)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
if (-not $Python) {
    $Python = $env:CARDIOSCOPE_PYTHON
}
if (-not $Python) {
    $localPython = Join-Path ([Environment]::GetFolderPath('UserProfile')) 'AppData\Local\Programs\Python\Python311\python.exe'
    $Python = if (Test-Path -LiteralPath $localPython) { $localPython } else { (Get-Command python.exe).Source }
}

$BuildRoot = Join-Path $ProjectRoot 'build\CardioAccountMgr'
$DistRoot = Join-Path $ProjectRoot 'dist\CardioAccountMgr'
New-Item -Path $BuildRoot -ItemType Directory -Force | Out-Null
$Icon = Join-Path $BuildRoot 'CardioAccountMgr.ico'

Push-Location -LiteralPath $ProjectRoot
try {
    & $Python -c 'import sys; from CardioAccountMgr.__main__ import QApplication, pulse_mark; app = QApplication(["CardioAccountMgr", "-platform", "offscreen"]); sys.exit(0 if pulse_mark(128).save(sys.argv[1], "ICO") else 1)' $Icon
    if ($LASTEXITCODE -ne 0) { throw 'Unable to create the application icon.' }

    & $Python -m PyInstaller --noconfirm --onefile --windowed --log-level WARN `
        --name CardioAccountMgr --paths $ProjectRoot --icon $Icon `
        --specpath $BuildRoot --workpath $BuildRoot --distpath $DistRoot `
        (Join-Path $PSScriptRoot '__main__.py')
    if ($LASTEXITCODE -ne 0) { throw 'CardioAccountMgr packaging failed.' }
    Get-Item -LiteralPath (Join-Path $DistRoot 'CardioAccountMgr.exe')
} finally {
    Pop-Location
}
