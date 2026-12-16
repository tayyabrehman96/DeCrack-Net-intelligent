@echo off
cd /d "%~dp0"
if not exist "venv\Scripts\activate.bat" (
  echo Creating virtual environment...
  python -m venv venv
  call venv\Scripts\activate.bat
  pip install -r "%~dp0..\requirements.txt"
) else (
  call venv\Scripts\activate.bat
)
python roadpav_desktop.py
pause
