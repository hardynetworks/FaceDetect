@echo off
rem FaceSort one-time setup: creates a private Python environment and installs
rem the right GPU runtime for this PC. Needs Python 3.10-3.13 from python.org.
setlocal
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
if not exist .venv (
  echo Creating Python environment...
  %PY% -m venv .venv || goto :fail
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt || goto :fail
where nvidia-smi >nul 2>nul
if %errorlevel%==0 (
  echo NVIDIA GPU found: installing the CUDA runtime.
  python -m pip install -r requirements-nvidia.txt || goto :fail
) else (
  echo No NVIDIA GPU found: installing DirectML for AMD / Intel GPUs.
  python -m pip install -r requirements-directml.txt || goto :fail
)
echo.
echo Setup finished. Double-click FaceSort.bat to start.
pause
exit /b 0
:fail
echo Setup failed. See the messages above.
pause
exit /b 1
