# Mero Trade — 24/7 Windows Cloud VPS Setup Guide

This guide deploys **Mero Trade (`v3.00`)** alongside **Deriv MetaTrader 5 Terminal** onto a Windows VPS so the `H4+H1` AI scanner, Telegram signal & execution bot (`@mero_trade_bot`), and MT5 breakeven/trailing trade manager run **24/7 even when your personal PC is turned off**.

---

## 1. Recommended Windows VPS Specs

Any standard Windows VPS provider (Contabo, Kamatera, Vultr, AWS Lightsail, ForexVPS, etc.) works smoothly:
- **OS:** Windows Server 2022 or Windows 10/11 (x64) with Remote Desktop (RDP)
- **CPU / RAM:** 2 vCPU, 4 GB RAM (minimum)
- **Storage:** 40+ GB SSD

---

## 2. Install Prerequisites on the VPS

Connect to the VPS over RDP and install:
1. **Git for Windows**
2. **Python 3.11+** (ensure *"Add Python to PATH"* is checked)
3. **Deriv MetaTrader 5 Terminal** (download directly from Deriv)

---

## 3. Clone Repo, Create `.venv`, and Configure `.env`

Open PowerShell inside your VPS workspace folder (e.g., `C:\Bots`):

```powershell
git clone https://github.com/me-rodev/Mero_trade.git
cd Mero_trade

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install numpy pandas websockets
```

Create `.env` in the repository root (`C:\Bots\Mero_trade\.env`) using your existing Telegram bot credentials (never commit `.env` to Git):

```env
TELEGRAM_BOT_TOKEN=your_bot_token_here
TELEGRAM_CHAT_ID=your_chat_id_here
```

Quick check to verify all 17 unit tests pass on the VPS:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe tests\test_pipeline.py
```

---

## 4. CRITICAL: Disable Local PC Bot & EA First (Prevent 409 Conflicts)

> **Only ONE machine can poll `@mero_trade_bot` and run `MeroTradeBridgeEA` on the same Demo account at a time.**

Before starting Mero Trade on your VPS:
1. On your **local PC**, close any running `start_bot.ps1` / Python daemon window.
2. On your **local PC's MT5**, click **Algo Trading** so it turns **RED** (disabled) or remove `MeroTradeBridgeEA` from the chart so the local PC cannot send duplicate orders or overwrite bridge files.

---

## 5. Set Up Deriv MT5 & `MeroTradeBridgeEA v3.00` on the VPS

1. Open Deriv MT5 on the VPS and log into your **Deriv-Demo** account.
2. Inside MT5, click **File -> Open Data Folder -> `MQL5\Experts\`**.
3. Copy `scripts\MeroTradeBridgeEA.mq5` into that `MQL5\Experts\` folder.
4. Open MetaEditor (`F4` inside MT5), open `MeroTradeBridgeEA.mq5`, and press **`F7` (Compile)** — verify `0 errors, 0 warnings`.
5. Attach `MeroTradeBridgeEA` to **one** open H1 chart (e.g., `XAUUSD` or `EURUSD`):
   - Check **Allow Algo Trading** in the EA settings tab.
   - Keep `InpDemoOnly = true` (default safeguard).
6. Confirm the toolbar **Algo Trading** button is **GREEN** (`Ctrl+E`).

---

## 6. Install the 24/7 Watchdog Scheduled Task

Run PowerShell **as Administrator** inside `Mero_trade`:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\install_vps_tasks.ps1 -StartNow
```

What `install_vps_tasks.ps1` + `vps_watchdog.ps1` do automatically:
- Disables Windows AC standby, hibernate, and disk sleep timeouts (`powercfg`).
- Registers `MeroTrade24x7Watchdog` in **Windows Task Scheduler** with **unlimited execution time** (`ExecutionTimeLimit = 0`) and automatic restart on failure.
- Enforces a single-instance kernel mutex (`Global\MeroTrade24x7Watchdog`) so two bots can never run side by side.
- Monitors `terminal64.exe` every 30s (auto-launching MT5 minimized if it exits) and restarts the Python bot with exponential backoff if disconnected/crashed, sending a Telegram alert and writing rotating logs to `logs\watchdog.log`.

---

## 7. Disconnecting From RDP Safely (Do NOT Sign Out)

- **Close the RDP window using the `X` button** — **DO NOT click Start -> Sign Out**. Signing out terminates your Windows user session and shuts down MT5 (`terminal64.exe`).
- **Optional (for unattended VPS reboots):** Configure Windows **AutoLogon** (Sysinternals `Autologon.exe`) so that if your VPS provider reboots Windows overnight for updates, the user session logs in automatically and `AtLogOn` restarts MT5 + the watchdog cleanly.

---

## 8. Monitoring, Updating & Rollback

Check service health and live logs anytime:

```powershell
Get-ScheduledTaskInfo -TaskName MeroTrade24x7Watchdog
Get-Content .\logs\watchdog.log -Tail 40 -Wait
Get-Content .\logs\bot_stderr.log -Tail 40
```

Update to the latest GitHub release cleanly:

```powershell
Stop-ScheduledTask -TaskName MeroTrade24x7Watchdog
git pull origin main
# If MeroTradeBridgeEA.mq5 changed, re-copy and recompile (F7) inside MT5 MetaEditor
Start-ScheduledTask -TaskName MeroTrade24x7Watchdog
```

Uninstall the scheduled task:

```powershell
.\scripts\install_vps_tasks.ps1 -Uninstall
```

Roll back to a prior tagged version (e.g., `v2.0.1` or `v3.0.0`):

```powershell
Stop-ScheduledTask -TaskName MeroTrade24x7Watchdog
git checkout v2.0.1
Start-ScheduledTask -TaskName MeroTrade24x7Watchdog
```
