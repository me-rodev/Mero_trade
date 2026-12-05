param(
    [switch]$AllowLive,
    [switch]$APlusOnly
)

# Mero Trade Isolated Micro $50 Volatility Profile Launcher
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PSScriptRoot\src"
$extraArgs = @("--profile", "micro50", "--daemon")

if ($AllowLive) {
    Write-Host "WARNING: Real-money execution UNLOCKED for Micro `$50 profile (--allow-live)!" -ForegroundColor Yellow
    $extraArgs += "--allow-live"
} else {
    Write-Host "Starting Micro `$50 Volatility Profile in safe Demo/Signal mode (pass -AllowLive to unlock Real MT5)..." -ForegroundColor Cyan
}

if ($APlusOnly) {
    $extraArgs += "--a-plus-only"
}

& "$PSScriptRoot\.venv\Scripts\python.exe" -m mero_trade.notifications.telegram_setup @extraArgs
