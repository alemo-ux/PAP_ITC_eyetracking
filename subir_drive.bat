@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Primero instala el entorno .venv
 pause
 exit /b 1
)
rem Copia a Google Drive los videos pantalla_mirada.mp4 que falten.
rem Primera vez: subir_drive.bat --configurar
.venv\Scripts\python.exe drive_sync.py %*
pause
