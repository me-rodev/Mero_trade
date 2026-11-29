#Requires -Version 5.1
<#
.SYNOPSIS
    Registers (or removes) the Mero Trade 24/7 Watchdog in Windows Task Scheduler.
.DESCRIPTION
    Configures MeroTrade24x7Watchdog to run automatically at logon/startup with
    unlimited execution time and auto-restart on failure, and disables VPS AC
    standby/hibernate sleep timeouts so MT5 and the bot never pause.
#>

[CmdletBinding()]
param(
    [string]$TaskName = "MeroTrade24x7Watchdog",
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$Mt5TerminalPath = "",
    [ValidateSet("AtLogOn", "AtStartup")]
    [string]$TriggerMode = "AtLogOn",
    [int]$ScanIntervalSec = 60,
    [switch]$KeepSleepEnabled,
    [switch]$StartNow,
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"

if ($Uninstall) {
    $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($null -eq $existing) {
        Write-Host "Scheduled Task '$TaskName' does not exist." -ForegroundColor Yellow
        exit 0
    }
    try {
        Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    }
    catch {
        # Ignore if already stopped
    }
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Unregistered Scheduled Task '$TaskName'." -ForegroundColor Green
    exit 0
}

if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    $ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}
$ProjectRoot = (Resolve-Path $ProjectRoot).Path
$WatchdogScript = Join-Path $ProjectRoot "scripts\vps_watchdog.ps1"

if (-not (Test-Path -LiteralPath $WatchdogScript)) {
    throw "Required watchdog script not found: $WatchdogScript"
}

if (-not $KeepSleepEnabled) {
    Write-Host "Disabling AC standby, hibernate, and disk sleep timeouts for 24/7 operation..." -ForegroundColor Cyan
    foreach ($settingName in @("standby-timeout-ac", "hibernate-timeout-ac", "disk-timeout-ac")) {
        try {
            & powercfg /change $settingName 0 2>$null
            if ($LASTEXITCODE -ne 0) {
                Write-Warning "Could not apply 'powercfg /change $settingName 0' (run PowerShell as Administrator to enforce VPS power settings)."
                break
            }
        }
        catch {
            Write-Warning "Could not update powercfg '$settingName': $($_.Exception.Message)"
            break
        }
    }
}

$argParts = @(
    "-NoProfile",
    "-NonInteractive",
    "-ExecutionPolicy", "Bypass",
    "-WindowStyle", "Hidden",
    "-File", "`"$WatchdogScript`"",
    "-ProjectRoot", "`"$ProjectRoot`"",
    "-ScanIntervalSec", "$ScanIntervalSec"
)
if (-not [string]::IsNullOrWhiteSpace($Mt5TerminalPath)) {
    $argParts += @("-Mt5TerminalPath", "`"$Mt5TerminalPath`"")
}
$argString = $argParts -join " "

$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $argString -WorkingDirectory $ProjectRoot

if ($TriggerMode -eq "AtStartup") {
    $trigger = New-ScheduledTaskTrigger -AtStartup
}
else {
    $trigger = New-ScheduledTaskTrigger -AtLogOn
}

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 999 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -MultipleInstances IgnoreNew

try {
    Register-ScheduledTask `
        -TaskName $TaskName `
        -Action $action `
        -Trigger $trigger `
        -Settings $settings `
        -Description "Mero Trade 24/7 Watchdog (Deriv MT5 + Telegram AI Signal Bot)" `
        -Force | Out-Null
    Write-Host "Registered Scheduled Task '$TaskName' ($TriggerMode, ExecutionTimeLimit=Unlimited)." -ForegroundColor Green
}
catch {
    throw "Failed to register Scheduled Task '$TaskName': $($_.Exception.Message). Try running PowerShell as Administrator."
}

if ($StartNow) {
    Start-ScheduledTask -TaskName $TaskName
    Write-Host "Started Scheduled Task '$TaskName' in the background." -ForegroundColor Green
}

Write-Host ""
Write-Host "Useful management commands:" -ForegroundColor Cyan
Write-Host "  Check status : Get-ScheduledTaskInfo -TaskName $TaskName"
Write-Host "  View logs    : Get-Content `"$ProjectRoot\logs\watchdog.log`" -Tail 40 -Wait"
Write-Host "  Stop service : Stop-ScheduledTask -TaskName $TaskName"
Write-Host "  Uninstall    : .\scripts\install_vps_tasks.ps1 -Uninstall"
