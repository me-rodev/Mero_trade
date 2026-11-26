# Mero Trade Live Telegram Bot & Deriv MT5 Bridge Service Launcher
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PSScriptRoot\src"
Write-Host "Starting Mero Trade AI Telegram Bot & Deriv MT5 Demo Bridge..." -ForegroundColor Cyan
& "$PSScriptRoot\.venv\Scripts\python.exe" -m mero_trade.notifications.telegram_setup --daemon
