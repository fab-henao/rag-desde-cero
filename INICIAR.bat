@echo off
rem Doble clic aqui para arrancar todo el curso y abrir el Laboratorio RAG.
chcp 65001 >nul
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0iniciar.ps1" %*
echo.
echo Puedes cerrar esta ventana.
pause
