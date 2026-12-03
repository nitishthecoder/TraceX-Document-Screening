$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location (Join-Path $root "backend")
if (-not (Test-Path "venv\Scripts\python.exe")) { throw "Run .\scripts\setup.ps1 first." }
& ".\venv\Scripts\python.exe" -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
