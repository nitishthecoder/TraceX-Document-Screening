$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location (Join-Path $root "frontend")
if (-not (Test-Path "node_modules")) { throw "Run .\scripts\setup.ps1 first." }
npm.cmd run dev
