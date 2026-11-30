@echo off
cd /d "%~dp0"
rem Busca Python 3.11 (mediapipe 0.10.21 no se instala con 3.12 o posterior).
set "PY="
py -3.11 --version >nul 2>&1 && set "PY=py -3.11"
if not defined PY (
  python --version 2>&1 | findstr /b /c:"Python 3.11" >nul && set "PY=python"
)
if not defined PY (
  echo No encontre Python 3.11 de 64 bits.
  echo Instalalo con:  winget install Python.Python.3.11
  echo Luego cierra esta ventana y vuelve a abrir instalar.bat
  pause
  exit /b 1
)
echo Usando %PY%
%PY% -m venv .venv
if errorlevel 1 goto error
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto error
.venv\Scripts\python.exe descargar_modelo.py
if errorlevel 1 goto error
echo Instalacion terminada. Abre iniciar.bat
pause
exit /b 0
:error
echo No se completo la instalacion. Conserva este mensaje para revisar el error.
pause
exit /b 1
