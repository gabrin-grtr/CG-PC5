@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if %ERRORLEVEL%==0 (
    set "PYCMD=py -3"
) else (
    set "PYCMD=python"
)

%PYCMD% -m pip install --upgrade pip pyinstaller
%PYCMD% -m pip install -r requirements.txt
%PYCMD% -m PyInstaller --noconfirm --clean --windowed --name TresVocesUnPuma ^
    --add-data "assets;assets" ^
    --add-data "src\shaders;src\shaders" ^
    run_game.py

echo.
echo Ejecutable Windows generado en: dist\TresVocesUnPuma\TresVocesUnPuma.exe
pause
