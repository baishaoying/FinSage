@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title FinSage

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" start.py %*
  goto :done
)

set "PY="
python --version >nul 2>nul && set "PY=python"
if not defined PY (
  py -3 --version >nul 2>nul && set "PY=py -3"
)
if not defined PY (
  echo [FinSage] 未找到 Python，请先安装 Python 3.10 及以上并勾选 "Add python.exe to PATH"
  echo 下载地址：https://www.python.org/downloads/
  pause
  exit /b 1
)

%PY% start.py %*

:done
if errorlevel 1 (
  echo.
  echo [FinSage] 启动失败，请查看上面的错误信息。
  pause
)
endlocal
