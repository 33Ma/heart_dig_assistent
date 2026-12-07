[CmdletBinding()]
param(
    [ValidateSet("onedir", "onefile")]
    [string]$Mode = "onedir",
    [switch]$Clean,
    [switch]$InstallMissing,
    [switch]$IncludeDemoDicom
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot ".")).Path
$DistRoot = Join-Path $ProjectRoot "dist"
$BuildRoot = Join-Path $ProjectRoot "build"

function Resolve-Python {
    $candidates = @(
        $env:CARDIOSCOPE_PYTHON,
        (Get-Command python -ErrorAction SilentlyContinue).Source,
        "C:\Users\lenovo\AppData\Local\Programs\Python\Python311\python.exe",
        (Get-Command py -ErrorAction SilentlyContinue).Source
    )
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate)) {
            & $candidate -c "import sys" *> $null
            if ($LASTEXITCODE -eq 0) {
                return (Resolve-Path -LiteralPath $candidate).Path
            }
        }
    }
    throw "未找到可用的 Python。可通过 CARDIOSCOPE_PYTHON 指定 python.exe。"
}

function Invoke-Python {
    param([Parameter(Mandatory = $true)][string[]]$Arguments)
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python 命令失败（退出码 $LASTEXITCODE）：$($Arguments -join ' ')"
    }
}

$Python = Resolve-Python
Write-Host "使用 Python: $Python"

if ($InstallMissing) {
    Invoke-Python @("-m", "pip", "install", "-r", (Join-Path $ProjectRoot "requirements.txt"), "pyinstaller")
}

Invoke-Python @("-c", "import PyInstaller; print('PyInstaller', PyInstaller.__version__)")

$env:CARDIOSCOPE_BUILD_MODE = $Mode
$env:CARDIOSCOPE_INCLUDE_DEMO_DICOM = if ($IncludeDemoDicom) { "1" } else { "0" }

if ($Clean) {
    foreach ($target in @($BuildRoot, $DistRoot)) {
        if (Test-Path -LiteralPath $target) {
            $resolvedTarget = (Resolve-Path -LiteralPath $target).Path
            if ($resolvedTarget -notlike "$ProjectRoot\*") {
                throw "拒绝清理工作区外路径: $resolvedTarget"
            }
            Remove-Item -LiteralPath $resolvedTarget -Recurse -Force
        }
    }
}

Invoke-Python @(
    "-m", "PyInstaller",
    "--noconfirm",
    "--clean",
    "--log-level=WARN",
    "--distpath", $DistRoot,
    "--workpath", $BuildRoot,
    (Join-Path $ProjectRoot "CardioScope.spec")
)

$artifact = if ($Mode -eq "onefile") {
    Join-Path $DistRoot "CardioScope.exe"
} else {
    Join-Path $DistRoot "CardioScope\CardioScope.exe"
}

if (-not (Test-Path -LiteralPath $artifact)) {
    throw "打包完成但未找到产物: $artifact"
}

$sizeMb = [math]::Round((Get-Item -LiteralPath $artifact).Length / 1MB, 2)
Write-Host "打包完成: $artifact ($sizeMb MB)" -ForegroundColor Green
