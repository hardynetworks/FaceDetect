@echo off
rem FaceSort one-time setup: creates a private Python environment and installs
rem the right GPU runtime for this PC.
rem The GPU runtime (ONNX Runtime) only ships for 64-bit Python 3.11 to 3.14,
rem so this script looks for one of those, even if a newer Python is installed.
setlocal enabledelayedexpansion
cd /d "%~dp0"

set PY=
for %%V in (3.13 3.12 3.14 3.11) do (
  if not defined PY (
    py -%%V-64 -c "import sys" >nul 2>nul && set PY=py -%%V-64
  )
)
if not defined PY (
  echo.
  echo FaceSort needs 64-bit Python 3.11, 3.12, 3.13 or 3.14.
  echo The GPU runtime is not available yet for newer Python versions.
  echo Install Python 3.13 ^(Windows installer, 64-bit^) from
  echo   https://www.python.org/downloads/windows/
  echo You can keep your other Python installed. Then run setup.bat again.
  pause
  exit /b 1
)
echo Using: & %PY% --version

rem Rebuild the environment if it was made with an unsupported Python.
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe -c "import sys,struct; ok=(3,11)<=sys.version_info[:2]<=(3,14) and struct.calcsize('P')==8; sys.exit(0 if ok else 1)" || (
    echo Removing old environment made with an unsupported Python...
    rmdir /s /q .venv
  )
)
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
python -c "import onnxruntime as o; print('GPU runtime ready:', o.get_available_providers())"
echo.
echo Setup finished. Double-click FaceSort.bat to start.
pause
exit /b 0
:fail
echo Setup failed. See the messages above.
pause
exit /b 1
