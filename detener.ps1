<#
.SYNOPSIS
  Detiene el Laboratorio RAG y los contenedores del curso (docker compose stop). NO borra datos.

.DESCRIPTION
  - Cierra el servidor del laboratorio (el proceso que escucha en el puerto 8000 o en LAB_PUERTO).
  - Ejecuta "docker compose stop": Qdrant se detiene, pero sus datos siguen en el volumen de Docker.
  - Ollama se queda abierto (es una app de Windows; ciérrala desde su icono si quieres).
#>
$ErrorActionPreference = 'Continue'
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }
Set-Location -LiteralPath $PSScriptRoot

function Write-Ok([string]$t) { Write-Host "  ✔ $t" -ForegroundColor Green }
function Write-Info([string]$t) { Write-Host "  · $t" -ForegroundColor Gray }
function Write-Aviso([string]$t) { Write-Host "  ! $t" -ForegroundColor Yellow }

Write-Host ""
Write-Host "  ◈ LABORATORIO RAG · apagado" -ForegroundColor Cyan

# 1. servidor del laboratorio
$puerto = if ($env:LAB_PUERTO) { [int]$env:LAB_PUERTO } else { 8000 }
$conexiones = @(Get-NetTCPConnection -LocalPort $puerto -State Listen -ErrorAction SilentlyContinue)
if ($conexiones.Count -eq 0) {
    Write-Info "El laboratorio no estaba abierto (nada escucha en el puerto $puerto)."
} else {
    foreach ($idProceso in ($conexiones | Select-Object -ExpandProperty OwningProcess -Unique)) {
        $proc = Get-Process -Id $idProceso -ErrorAction SilentlyContinue
        if (-not $proc) { continue }
        if ($proc.ProcessName -match '^(python|pythonw|uv|laboratorio|uvicorn)$') {
            Stop-Process -Id $idProceso -Force -Confirm:$false -ErrorAction SilentlyContinue
            Write-Ok "Laboratorio detenido (proceso $($proc.ProcessName) $idProceso, puerto $puerto)"
        } else {
            Write-Aviso "El puerto $puerto lo usa '$($proc.ProcessName)' (PID $idProceso), que no parece el laboratorio. No lo toco."
        }
    }
}

# 2. contenedores (sin borrar datos)
cmd /c "docker info >nul 2>&1"
if ($LASTEXITCODE -eq 0) {
    Write-Info 'docker compose stop'
    & docker compose stop
    if ($LASTEXITCODE -eq 0) { Write-Ok 'Contenedores detenidos (los datos de Qdrant se conservan).' }
    else { Write-Aviso 'docker compose stop devolvió un error (mira el mensaje de arriba).' }
} else {
    Write-Info 'Docker no está en marcha: no hay contenedores que detener.'
}
Write-Info 'Ollama sigue abierto. Para cerrarlo usa su icono junto al reloj.'
Write-Host ""
