<#
start_bot.ps1

PowerShell runner for live_bot.py:
- Creates a venv if missing (.venv or venv)
- Activates the venv in the current shell (dot-sourcing)
- Installs requirements once (if requirements.txt exists)
- Runs live_bot.py in a restart loop with 5s delay on exit
#>

Set-StrictMode -Version Latest
Push-Location $PSScriptRoot

Write-Host "Runner starting in folder: $PSScriptRoot"

# --- locate or create venv ---
$activateRel = $null
if (Test-Path ".\.venv\Scripts\Activate.ps1") {
    $activateRel = ".\.venv\Scripts\Activate.ps1"
} elseif (Test-Path ".\venv\Scripts\Activate.ps1") {
    $activateRel = ".\venv\Scripts\Activate.ps1"
} else {
    Write-Host "No virtualenv found. Creating 'venv'..."
    python -m venv venv
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to create virtualenv. Ensure Python is on PATH."
        Pop-Location
        exit 1
    }
    $activateRel = ".\venv\Scripts\Activate.ps1"
}

# --- dot-source Activate.ps1 in current shell ---
try {
    $actPath = (Resolve-Path -Path $activateRel -ErrorAction Stop).Path
    Write-Host "Activating virtualenv: $actPath"
    # Dot-source to change current session
    . "$actPath"
} catch {
    Write-Error "Failed to locate/activate venv: $_"
    Pop-Location
    exit 1
}

# --- install requirements once ---
if (Test-Path ".\requirements.txt") {
    if (-not (Test-Path ".\.requirements_installed")) {
        Write-Host "Installing packages from requirements.txt ..."
        python -m pip install -r .\requirements.txt
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "pip install returned an error. You can inspect output and re-run manually."
            # continue anyway (you may change behavior if you want to abort)
        } else {
            New-Item -Path .\.requirements_installed -ItemType File -Force | Out-Null
            Write-Host "requirements installed."
        }
    } else {
        Write-Host "requirements previously installed; skipping."
    }
} else {
    Write-Host "No requirements.txt found; skipping pip install."
}

# --- main loop: run the bot and auto-restart ---
while ($true) {
    $start = Get-Date
    Write-Host "[$($start.ToString('yyyy-MM-dd HH:mm:ss'))] Starting live_bot.py"
    try {
        # run in the same window so you can see output/logs
        python .\live_bot.py
    } catch {
        Write-Error "Exception running live_bot.py: $_"
    }
    $exitTime = Get-Date
    Write-Host "[$($exitTime.ToString('yyyy-MM-dd HH:mm:ss'))] live_bot.py exited. Restarting in 5 seconds..."
    Start-Sleep -Seconds 5
}

# never reached, but keep clean-up
Pop-Location