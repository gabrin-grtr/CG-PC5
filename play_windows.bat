@echo off
setlocal
cd /d "%~dp0"

if exist "dist\TresVocesUnPuma\TresVocesUnPuma.exe" (
    start "" "dist\TresVocesUnPuma\TresVocesUnPuma.exe" %*
    exit /b 0
)

set "PYCMD="
where py >nul 2>nul
if %ERRORLEVEL%==0 (
    set "PYCMD=py -3"
) else (
    where python >nul 2>nul
    if %ERRORLEVEL%==0 set "PYCMD=python"
)

if "%PYCMD%"=="" (
    echo No se encontro Python 3 ni el ejecutable compilado.
    pause
    exit /b 1
)

%PYCMD% -c "import pygame, OpenGL, numpy" >nul 2>nul
if %ERRORLEVEL%==0 (
    %PYCMD% run_game.py %*
    exit /b 0
)

if not exist ".venv\Scripts\python.exe" (
    %PYCMD% -m venv .venv
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\python.exe -m pip install -r requirements.txt
)
.venv\Scripts\python.exe run_game.py %*
