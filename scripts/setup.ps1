$ErrorActionPreference = "Stop"
Write-Host "=== TraceX setup ===" -ForegroundColor Cyan
if (-not (Get-Command py -ErrorAction SilentlyContinue)) { throw "Python launcher 'py' not found. Install Python 3.11 or 3.12." }
if (-not (Get-Command node -ErrorAction SilentlyContinue)) { throw "Node.js not found. Install Node.js LTS." }
if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) { throw "npm not found. Reinstall Node.js with npm." }
Write-Host "Python: $(py --version)"
Write-Host "Node: $(node -v)"
Write-Host "npm: $(npm.cmd -v)"
$root = Split-Path $PSScriptRoot -Parent
Push-Location (Join-Path $root "backend")
if (-not (Test-Path "venv")) { py -3.12 -m venv venv }
& ".\venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\venv\Scripts\pip.exe" install -r requirements.txt
Pop-Location
Push-Location (Join-Path $root "frontend")
npm.cmd install
Pop-Location
Write-Host "`nTraceX setup complete. Start backend and frontend in separate terminals." -ForegroundColor Green
