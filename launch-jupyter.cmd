@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please run the setup commands in README.md first.
  pause
  exit /b 1
)
set "IPYTHONDIR=%CD%\data\ipython"
set "JUPYTER_RUNTIME_DIR=%CD%\data\jupyter-runtime"
set "JUPYTER_CONFIG_DIR=%CD%\data\jupyter-config"
".venv\Scripts\python.exe" -m raglab local-db start
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m jupyterlab --ServerApp.ip=127.0.0.1 --ServerApp.root_dir="%CD%"
