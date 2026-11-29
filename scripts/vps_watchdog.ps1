#Requires -Version 5.1
<#
.SYNOPSIS
    Mero Trade 24/7 Cloud VPS Supervisor Watchdog.
.DESCRIPTION
    Keeps Deriv MetaTrader 5 Terminal (with MeroTradeBridgeEA v3.00) and the
    Mero Trade H4+H1 Telegram AI Signal Bot running continuously on a Windows VPS.
    Uses a single-instance kernel Mutex to prevent duplicate Telegram polling (409 Conflict).
#>

[CmdletBinding()]
param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$Mt5TerminalPath = "",
    [int]$ScanIntervalSec = 60,
    [int]$Mt5CheckIntervalSec = 30,
    [int]$BaseBackoffSec = 10,
    [int]$MaxBackoffSec = 300,
    [switch]$SkipMt5Launch
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    $ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}
$ProjectRoot = (Resolve-Path $ProjectRoot).Path
$LogsDir = Join-Path $ProjectRoot "logs"
$WatchdogLog = Join-Path $LogsDir "watchdog.log"
$BotStdoutLog = Join-Path $LogsDir "bot_stdout.log"
$BotStderrLog = Join-Path $LogsDir "bot_stderr.log"
$EnvFilePath = Join-Path $ProjectRoot ".env"
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$MaxLogBytes = 5242880  # 5 MB

if (-not (Test-Path $LogsDir)) {
    New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null
}

function Rotate-LogIfOversized {
    param([string]$FilePath)
    try {
        if (Test-Path $FilePath) {
            $item = Get-Item -LiteralPath $FilePath -ErrorAction SilentlyContinue
            if ($null -ne $item -and $item.Length -gt $MaxLogBytes) {
                $backup = "$FilePath.1"
                Move-Item -LiteralPath $FilePath -Destination $backup -Force -ErrorAction SilentlyContinue
            }
        }
    }
    catch {
        # Best-effort rotation only
    }
}

function Write-WatchdogLog {
    param(
        [string]$Message,
        [ValidateSet("INFO", "WARN", "ERROR")]
        [string]$Level = "INFO"
    )
    $ts = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    $line = "[$ts] [$Level] $Message"
    try {
        Rotate-LogIfOversized -FilePath $WatchdogLog
        Add-Content -LiteralPath $WatchdogLog -Value $line -Encoding UTF8
    }
    catch {
        # Non-fatal if file is momentarily locked
    }
    if ([Environment]::UserInteractive -or $Host.Name -eq "ConsoleHost") {
        Write-Host $line
    }
}

function Read-DotEnv {
    param([string]$Path)
    $map = @{}
    if (-not (Test-Path -LiteralPath $Path)) {
        return $map
    }
    try {
        $lines = Get-Content -LiteralPath $Path -Encoding UTF8 -ErrorAction SilentlyContinue
        foreach ($raw in $lines) {
            if ($null -eq $raw) { continue }
            $line = $raw.Trim()
            if ([string]::IsNullOrWhiteSpace($line) -or $line.StartsWith("#")) {
                continue
            }
            $eqIdx = $line.IndexOf("=")
            if ($eqIdx -lt 1) {
                continue
            }
            $key = $line.Substring(0, $eqIdx).Trim()
            $val = $line.Substring($eqIdx + 1).Trim()
            if ($val.Length -ge 2) {
                if (($val.StartsWith('"') -and $val.EndsWith('"')) -or ($val.StartsWith("'") -and $val.EndsWith("'"))) {
                    $val = $val.Substring(1, $val.Length - 2)
                }
            }
            $map[$key] = $val
        }
    }
    catch {
        # Non-fatal
    }
    return $map
}

function Send-TelegramAlert {
    param(
        [string]$Message,
        [string]$EnvPath
    )
    $cfg = Read-DotEnv -Path $EnvPath
    $token = $cfg["TELEGRAM_BOT_TOKEN"]
    if ([string]::IsNullOrWhiteSpace($token)) {
        $token = $env:TELEGRAM_BOT_TOKEN
    }
    $chatId = $cfg["TELEGRAM_CHAT_ID"]
    if ([string]::IsNullOrWhiteSpace($chatId)) {
        $chatId = $env:TELEGRAM_CHAT_ID
    }
    if ([string]::IsNullOrWhiteSpace($token) -or [string]::IsNullOrWhiteSpace($chatId)) {
        return
    }

    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        $uri = "https://api.telegram.org/bot$token/sendMessage"
        $payload = @{
            chat_id = $chatId
            text    = $Message
        } | ConvertTo-Json -Compress
        $utf8Bytes = [System.Text.Encoding]::UTF8.GetBytes($payload)
        Invoke-RestMethod -Method Post -Uri $uri -ContentType "application/json; charset=utf-8" -Body $utf8Bytes -TimeoutSec 10 | Out-Null
    }
    catch {
        Write-WatchdogLog -Message "Telegram alert failed (non-fatal): $($_.Exception.GetType().Name)" -Level "WARN"
    }
}

function Resolve-Mt5TerminalPath {
    param([string]$PreferredPath)
    if (-not [string]::IsNullOrWhiteSpace($PreferredPath)) {
        if (Test-Path -LiteralPath $PreferredPath) {
            return (Resolve-Path -LiteralPath $PreferredPath).Path
        }
    }

    $roots = @($env:ProgramFiles)
    if (${env:ProgramFiles(x86)}) {
        $roots += ${env:ProgramFiles(x86)}
    }

    $candidateSubPaths = @(
        "MetaTrader 5 Terminal\terminal64.exe",
        "Deriv MT5 Terminal\terminal64.exe",
        "MetaTrader 5\terminal64.exe"
    )
    foreach ($root in $roots) {
        if ([string]::IsNullOrWhiteSpace($root)) { continue }
        foreach ($sub in $candidateSubPaths) {
            $full = Join-Path $root $sub
            if (Test-Path -LiteralPath $full) {
                return $full
            }
        }
        $dirs = Get-ChildItem -LiteralPath $root -Directory -ErrorAction SilentlyContinue | Where-Object {
            $_.Name -like "*MetaTrader*" -or $_.Name -like "*Deriv*"
        }
        foreach ($d in $dirs) {
            $exe = Join-Path $d.FullName "terminal64.exe"
            if (Test-Path -LiteralPath $exe) {
                return $exe
            }
        }
    }
    return $null
}

$script:Mt5MissingWarned = $false
$script:ResolvedMt5Path = Resolve-Mt5TerminalPath -PreferredPath $Mt5TerminalPath

function Ensure-Mt5Running {
    if ($SkipMt5Launch) {
        return
    }
    $procs = Get-Process -Name "terminal64" -ErrorAction SilentlyContinue
    if ($null -ne $procs -and @($procs).Count -gt 0) {
        return
    }
    if ([string]::IsNullOrWhiteSpace($script:ResolvedMt5Path)) {
        $script:ResolvedMt5Path = Resolve-Mt5TerminalPath -PreferredPath $Mt5TerminalPath
    }
    if ([string]::IsNullOrWhiteSpace($script:ResolvedMt5Path)) {
        if (-not $script:Mt5MissingWarned) {
            Write-WatchdogLog -Message "Deriv MT5 terminal64.exe not found automatically. Pass -Mt5TerminalPath if installed in a custom folder." -Level "WARN"
            $script:Mt5MissingWarned = $true
        }
        return
    }

    try {
        Write-WatchdogLog -Message "Deriv MT5 terminal64.exe is not running. Launching minimized from $($script:ResolvedMt5Path)..." -Level "WARN"
        Start-Process -FilePath $script:ResolvedMt5Path -WindowStyle Minimized | Out-Null
        Start-Sleep -Seconds 15
        Send-TelegramAlert -Message "Mero Trade Watchdog: Deriv MT5 Terminal was offline and has been launched automatically." -EnvPath $EnvFilePath
    }
    catch {
        Write-WatchdogLog -Message "Failed to launch MT5 Terminal: $($_.Exception.Message)" -Level "ERROR"
    }
}

$createdNew = $false
$mutex = New-Object System.Threading.Mutex($true, "Global\MeroTrade24x7Watchdog", [ref]$createdNew)
if (-not $createdNew) {
    Write-Warning "Another MeroTrade24x7Watchdog instance is already active. Exiting to prevent duplicate Telegram polling (409 Conflict)."
    $mutex.Dispose()
    exit 0
}

$activeBotProc = $null
try {
    if (-not (Test-Path -LiteralPath $PythonExe)) {
        $errMsg = "Virtual environment Python not found at $PythonExe. Create .venv before starting the watchdog."
        Write-WatchdogLog -Message $errMsg -Level "ERROR"
        Send-TelegramAlert -Message "Mero Trade Watchdog ERROR: $errMsg" -EnvPath $EnvFilePath
        exit 1
    }

    $env:PYTHONPATH = Join-Path $ProjectRoot "src"
    $env:PYTHONUNBUFFERED = "1"
    $backoffSec = [Math]::Max(1, $BaseBackoffSec)
    $restartCount = 0

    Write-WatchdogLog -Message "Watchdog started (ProjectRoot=$ProjectRoot, ScanInterval=${ScanIntervalSec}s, Mt5Path=$($script:ResolvedMt5Path))." -Level "INFO"
    Send-TelegramAlert -Message "Mero Trade 24/7 Watchdog started on VPS host ($env:COMPUTERNAME)." -EnvPath $EnvFilePath

    while ($true) {
        Ensure-Mt5Running
        Rotate-LogIfOversized -FilePath $BotStdoutLog
        Rotate-LogIfOversized -FilePath $BotStderrLog

        $startTime = Get-Date
        Write-WatchdogLog -Message "Launching Mero Trade daemon (attempt #$($restartCount + 1))..." -Level "INFO"

        $activeBotProc = Start-Process `
            -FilePath $PythonExe `
            -ArgumentList @("-m", "mero_trade.notifications.telegram_setup", "--daemon", "--scan-interval", "$ScanIntervalSec") `
            -WorkingDirectory $ProjectRoot `
            -NoNewWindow `
            -PassThru `
            -RedirectStandardOutput $BotStdoutLog `
            -RedirectStandardError $BotStderrLog

        while (-not $activeBotProc.HasExited) {
            Start-Sleep -Seconds ([Math]::Max(5, $Mt5CheckIntervalSec))
            if (-not $activeBotProc.HasExited) {
                Ensure-Mt5Running
            }
        }

        $activeBotProc.WaitForExit()
        $exitCode = $activeBotProc.ExitCode
        $activeBotProc = $null
        $uptimeSec = [int]((Get-Date) - $startTime).TotalSeconds
        $restartCount++

        if ($uptimeSec -ge 60) {
            $backoffSec = [Math]::Max(1, $BaseBackoffSec)
        }
        else {
            $backoffSec = [Math]::Min($MaxBackoffSec, $backoffSec * 2)
        }

        $exitMsg = "Bot exited (code=$exitCode, uptime=${uptimeSec}s) - restarting in ${backoffSec}s."
        Write-WatchdogLog -Message $exitMsg -Level "WARN"
        Send-TelegramAlert -Message "Mero Trade Watchdog: $exitMsg" -EnvPath $EnvFilePath
        Start-Sleep -Seconds $backoffSec
    }
}
finally {
    if ($null -ne $activeBotProc -and -not $activeBotProc.HasExited) {
        try {
            Stop-Process -Id $activeBotProc.Id -Force -ErrorAction SilentlyContinue
        }
        catch {
            # Ignore cleanup error
        }
    }
    if ($createdNew -and $null -ne $mutex) {
        try {
            $mutex.ReleaseMutex()
        }
        catch {
            # Ignore if already released
        }
    }
    if ($null -ne $mutex) {
        $mutex.Dispose()
    }
}
