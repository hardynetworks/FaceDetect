@echo off
rem FaceSort one-time setup.
rem The GPU runtime (ONNX Runtime) only ships for Python 3.11 to 3.14 so far.
rem If your installed Python is one of those, it is used. Otherwise (for example
rem Python 3.15) this script uses your Python to install the small "uv" tool,
rem which downloads a private Python 3.13 (kept in uv's own folder) and builds
rem the .venv folder from it. Your own Python install is not changed.
setlocal enabledelayedexpansion
cd /d "%~dp0"

rem Rebuild the environment if it was made with an unsupported Python.
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe -c "import sys,struct; ok=(3,11)<=sys.version_info[:2]<=(3,14) and struct.calcsize('P')==8; sys.exit(0 if ok else 1)" || (
    echo Removing old environment made with an unsupported Python...
    rmdir /s /q .venv
  )
)

if not exist .venv (
  set PY=
  for %%V in (3.13 3.12 3.14 3.11) do (
    if not defined PY (
      py -%%V-64 -c "import sys" >nul 2>nul && set PY=py -%%V-64
    )
  )
  if defined PY (
    echo Using installed Python:
    !PY! --version
    !PY! -m venv .venv || goto :fail
  ) else (
    set BASE=
    py -3 -c "import sys" >nul 2>nul && set BASE=py -3
    if not defined BASE python -c "import sys" >nul 2>nul && set BASE=python
    if not defined BASE (
      echo No Python found. Install Python from https://www.python.org/downloads/windows/
      goto :fail
    )
    echo Your Python is newer than the GPU runtime supports.
    echo Downloading a private Python 3.13 for FaceSort ^(about 30 MB, one time^)...
    !BASE! -m pip install --user --upgrade --quiet uv || goto :fail
    !BASE! -m uv venv --python 3.13 --seed .venv || goto :fail
  )
)

call .venv\Scripts\activate.bat
python --version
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
