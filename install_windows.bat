@echo off
py -3.11 -m venv .venv
if errorlevel 1 goto error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 goto error
echo.
echo Setup complete. Activate the environment with .venv\Scripts\activate.bat
pause
exit /b 0
:error
echo Setup failed. Confirm Python 3.11 (64-bit) is installed and available as py -3.11.
pause
exit /b 1
