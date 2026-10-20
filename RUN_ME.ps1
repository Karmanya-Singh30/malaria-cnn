<#
 One-command run for Windows PowerShell.
   1. Put the extracted dataset in  data\cell_images\  (folders Parasitized and Uninfected inside).
   2. Open PowerShell in this folder and run:
        powershell -ExecutionPolicy Bypass -File .\RUN_ME.ps1
 Options:  -DevFraction 0.1  (quick trial on 10% of the data)   -SkipBaseline   -Force   -DataDir <path>
#>
param(
    [string]$DataDir = "data\cell_images",
    [double]$DevFraction = 0,
    [switch]$SkipBaseline,
    [switch]$Force
)
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot

function Test-PythonCommand([string]$exe, [string[]]$exeArgs) {
    try {
        $v = & $exe @exeArgs -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        return ($LASTEXITCODE -eq 0 -and $v -in @("3.11", "3.12", "3.13"))
    } catch { return $false }
}

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    $launcher = $null
    if (Test-PythonCommand "py" @("-3.12")) { $launcher = @("py", "-3.12") }
    elseif (Test-PythonCommand "py" @("-3.13")) { $launcher = @("py", "-3.13") }
    elseif (Test-PythonCommand "python" @()) { $launcher = @("python") }
    if (-not $launcher) {
        Write-Host "Python 3.11-3.13 was not found. Install Python 3.12 from https://www.python.org/downloads/ (tick Add python.exe to PATH) and run this script again." -ForegroundColor Red; exit 1
    }
    Write-Host "Creating virtual environment (.venv) ..."
    $exe = $launcher[0]; $rest = @(); if ($launcher.Count -gt 1) { $rest = $launcher[1..($launcher.Count - 1)] }
    & $exe @rest -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Host "Could not create the virtual environment." -ForegroundColor Red; exit 1 }
    Write-Host "Installing requirements (several minutes the first time) ..."
    & $venvPython -m pip install --upgrade pip
    & $venvPython -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { Write-Host "pip install failed. Copy the error text above and send it for help." -ForegroundColor Red; exit 1 }
}

$argsList = @("run_all.py", "--data-dir", $DataDir)
if ($DevFraction -gt 0) { $argsList += @("--dev-fraction", "$DevFraction") }
if ($SkipBaseline) { $argsList += "--skip-baseline" }
if ($Force) { $argsList += "--force" }
& $venvPython @argsList
exit $LASTEXITCODE
