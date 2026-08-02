@echo off
REM run_bot.bat — Auto-run live_bot.py with venv creation + one-time requirements install
cd /d %~dp0
setlocal

REM --- pick .venv or venv if present, else create venv ---
if exist .venv\Scripts\activate.bat (
  set "VENV_ACT=.venv\Scripts\activate.bat"
) else if exist venv\Scripts\activate.bat (
  set "VENV_ACT=venv\Scripts\activate.bat"
) else (
  echo No virtualenv found — creating venv folder "venv"...
  python -m venv venv
  if errorlevel 1 (
    echo Failed to create virtualenv. Make sure Python is on PATH.
    pause
    exit /b 1
  )
  set "VENV_ACT=venv\Scripts\activate.bat"
)

REM --- activate the venv ---
call "%VENV_ACT%"

REM --- install requirements once (if requirements.txt exists) ---
if exist requirements.txt (
  if not exist .requirements_installed (
    echo Installing Python packages from requirements.txt ...
    pip install -r requirements.txt
    if errorlevel 1 (
      echo pip install returned an error. Press Y to continue anyway, any other key to exit.
      set /p CHOICE=Continue? (Y/N):
      if /I not "%CHOICE%"=="Y" (
        echo Exiting.
        pause
        exit /b 1
      )
    )
    echo installed > .requirements_installed
  )
)

REM --- main loop: run live_bot.py, restart after exit ---
:loop
echo [%date% %time%] Starting live_bot.py
python live_bot.py
echo [%date% %time%] live_bot.py exited with code %ERRORLEVEL%
echo Restarting in 5 seconds...
timeout /t 5 /nobreak > nul
goto loop

endlocal