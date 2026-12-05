<#
.SYNOPSIS
  Arranca todo lo que necesita el curso RAG desde cero y abre el Laboratorio visual.

.DESCRIPTION
  1. Comprueba uv.                       5. Arranca Qdrant (docker compose) y espera a que esté listo.
  2. Crea .env si no existe.             6. Instala/actualiza las librerías (uv sync).
  3. Abre Docker Desktop si hace falta.  7. Prepara los datos de práctica del laboratorio (lab_nebula).
  4. Abre Ollama y descarga modelos.     8. Arranca el laboratorio en http://localhost:8000

.PARAMETER SinNavegador
  No abre el navegador al arrancar el laboratorio.

.PARAMETER SoloServicios
  Prepara Docker, Ollama, Qdrant, librerías y datos, pero NO arranca el laboratorio.

.EXAMPLE
  .\iniciar.ps1
  .\iniciar.ps1 -SinNavegador
  .\iniciar.ps1 -SoloServicios
#>
param(
    [switch]$SinNavegador,
    [switch]$SoloServicios
)

$ErrorActionPreference = 'Continue'
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }
$Raiz = $PSScriptRoot
Set-Location -LiteralPath $Raiz

# ------------------------------------------------------------------ mensajes
function Write-Paso([string]$n, [string]$texto) { Write-Host ""; Write-Host "[$n] $texto" -ForegroundColor Cyan }
function Write-Ok([string]$texto) { Write-Host "  ✔ $texto" -ForegroundColor Green }
function Write-Mal([string]$texto) { Write-Host "  ✖ $texto" -ForegroundColor Red }
function Write-Aviso([string]$texto) { Write-Host "  ! $texto" -ForegroundColor Yellow }
function Write-Info([string]$texto) { Write-Host "  · $texto" -ForegroundColor Gray }
function Write-Arreglo([string]$texto) { Write-Host "    ➜ Cómo arreglarlo: $texto" -ForegroundColor Yellow }
function Stop-ConError {
    Write-Host ""
    Write-Host "  El arranque se detuvo. Lee el mensaje en rojo de arriba y prueba otra vez." -ForegroundColor Red
    exit 1
}

# ------------------------------------------------------------------ utilidades
function Test-Url([string]$url, [int]$segundos = 3) {
    try {
        $r = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec $segundos
        return ($r.StatusCode -ge 200 -and $r.StatusCode -lt 500)
    } catch {
        return $false
    }
}

function Wait-Condicion([scriptblock]$condicion, [int]$maxSegundos, [string]$que) {
    $inicio = Get-Date
    Write-Host "  · Esperando a $que (máx. $maxSegundos s) " -NoNewline -ForegroundColor Gray
    while (((Get-Date) - $inicio).TotalSeconds -lt $maxSegundos) {
        if (& $condicion) { Write-Host " listo" -ForegroundColor Green; return $true }
        Write-Host "." -NoNewline -ForegroundColor DarkGray
        Start-Sleep -Seconds 2
    }
    Write-Host " se acabó el tiempo" -ForegroundColor Red
    return $false
}

function Test-Docker {
    cmd /c "docker info >nul 2>&1"
    return ($LASTEXITCODE -eq 0)
}

function Get-ValorEnv([string]$clave, [string]$porDefecto) {
    $archivo = Join-Path $Raiz '.env'
    if (Test-Path -LiteralPath $archivo) {
        foreach ($linea in Get-Content -LiteralPath $archivo -Encoding UTF8) {
            if ($linea -match "^\s*$clave\s*=\s*(.+?)\s*$") { return $Matches[1].Trim('"').Trim("'") }
        }
    }
    return $porDefecto
}

function ConvertTo-UrlRapida([string]$url) { return $url -replace '://localhost', '://127.0.0.1' }

Write-Host ""
Write-Host "  ◈ LABORATORIO RAG · arranque" -ForegroundColor Cyan
Write-Host "  Carpeta: $Raiz" -ForegroundColor DarkGray

# ------------------------------------------------------------------ 1. uv
Write-Paso '1/8' 'Comprobando uv (el gestor de Python del curso)'
$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    Write-Mal 'No encuentro uv.'
    Write-Arreglo 'instálalo pegando esto en PowerShell y luego abre una ventana nueva:'
    Write-Host '      powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"' -ForegroundColor White
    Stop-ConError
}
Write-Ok "uv encontrado ($((& uv --version) 2>$null))"

# ------------------------------------------------------------------ 2. .env
Write-Paso '2/8' 'Configuración (.env)'
$envArchivo = Join-Path $Raiz '.env'
$envEjemplo = Join-Path $Raiz '.env.example'
if (-not (Test-Path -LiteralPath $envArchivo)) {
    if (Test-Path -LiteralPath $envEjemplo) {
        Copy-Item -LiteralPath $envEjemplo -Destination $envArchivo
        Write-Ok 'Creé .env a partir de .env.example'
    } else {
        Write-Aviso 'No hay .env ni .env.example: uso los valores por defecto.'
    }
} else {
    Write-Ok '.env ya existe'
}
$ModeloEmb = Get-ValorEnv 'MODELO_EMBEDDINGS' 'bge-m3'
$ModeloLlm = Get-ValorEnv 'MODELO_LLM' 'gemma3:4b'
$OllamaUrl = ConvertTo-UrlRapida (Get-ValorEnv 'OLLAMA_URL' 'http://localhost:11434')
$QdrantUrl = ConvertTo-UrlRapida (Get-ValorEnv 'QDRANT_URL' 'http://localhost:6333')
Write-Info "Modelo de embeddings: $ModeloEmb · LLM: $ModeloLlm"

# ------------------------------------------------------------------ 3. Docker
Write-Paso '3/8' 'Docker Desktop (donde vive Qdrant)'
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Mal 'Docker no está instalado (no encuentro el comando "docker").'
    Write-Arreglo 'instala Docker Desktop desde https://www.docker.com/products/docker-desktop/ y reinicia el PC.'
    Stop-ConError
}
if (Test-Docker) {
    Write-Ok 'Docker responde'
} else {
    $candidatos = @(
        (Join-Path $env:LOCALAPPDATA 'Programs\DockerDesktop\Docker Desktop.exe'),
        'C:\Program Files\Docker\Docker\Docker Desktop.exe'
    )
    $exe = $candidatos | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $exe) {
        Write-Mal 'Docker no responde y no encuentro "Docker Desktop.exe".'
        Write-Arreglo 'abre Docker Desktop desde el menú Inicio y vuelve a ejecutar este script.'
        Stop-ConError
    }
    Write-Info "Abriendo Docker Desktop: $exe"
    Start-Process -FilePath $exe | Out-Null
    if (Wait-Condicion { Test-Docker } 120 'Docker') {
        Write-Ok 'Docker responde'
    } else {
        Write-Mal 'Docker no respondió en 120 segundos.'
        Write-Arreglo 'espera a que el icono de la ballena deje de moverse (abajo a la derecha) y ejecuta otra vez .\iniciar.ps1'
        Stop-ConError
    }
}

# ------------------------------------------------------------------ 4. Ollama y modelos
Write-Paso '4/8' 'Ollama (la IA local) y sus modelos'
if (Test-Url "$OllamaUrl/api/tags") {
    Write-Ok "Ollama responde en $OllamaUrl"
} else {
    $appOllama = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama app.exe'
    if (Test-Path -LiteralPath $appOllama) {
        Write-Info 'Abriendo la aplicación de Ollama…'
        Start-Process -FilePath $appOllama | Out-Null
    } elseif (Get-Command ollama -ErrorAction SilentlyContinue) {
        Write-Info 'Arrancando "ollama serve" en segundo plano…'
        Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Hidden | Out-Null
    } else {
        Write-Mal 'Ollama no está instalado.'
        Write-Arreglo 'instálalo desde https://ollama.com/download y vuelve a ejecutar este script.'
        Stop-ConError
    }
    if (Wait-Condicion { Test-Url "$OllamaUrl/api/tags" 2 } 60 'Ollama') {
        Write-Ok "Ollama responde en $OllamaUrl"
    } else {
        Write-Mal 'Ollama no respondió en 60 segundos.'
        Write-Arreglo 'abre "Ollama" desde el menú Inicio (o ejecuta "ollama serve" en otra terminal) y repite.'
        Stop-ConError
    }
}
try {
    $instalados = @((Invoke-RestMethod -Uri "$OllamaUrl/api/tags" -TimeoutSec 5).models | ForEach-Object { $_.name })
} catch {
    $instalados = @()
}
foreach ($modelo in @($ModeloEmb, $ModeloLlm)) {
    $conLatest = if ($modelo -like '*:*') { $modelo } else { "$($modelo):latest" }
    if ($instalados -contains $modelo -or $instalados -contains $conLatest) {
        Write-Ok "Modelo $modelo instalado"
        continue
    }
    if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
        Write-Mal "Falta el modelo $modelo y no encuentro el comando ollama para descargarlo."
        Write-Arreglo "abre una terminal nueva y ejecuta: ollama pull $modelo"
        Stop-ConError
    }
    Write-Info "Descargando el modelo $modelo (solo la primera vez; puede tardar varios minutos)…"
    & ollama pull $modelo
    if ($LASTEXITCODE -eq 0) { Write-Ok "Modelo $modelo descargado" }
    else {
        Write-Mal "No se pudo descargar $modelo."
        Write-Arreglo "revisa tu conexión a internet y ejecuta: ollama pull $modelo"
        Stop-ConError
    }
}

# ------------------------------------------------------------------ 5. Qdrant
Write-Paso '5/8' 'Qdrant (la base de datos vectorial)'
if (Test-Url "$QdrantUrl/readyz") {
    Write-Ok "Qdrant ya está listo en $QdrantUrl"
} else {
    Write-Info 'docker compose up -d qdrant'
    & docker compose up -d qdrant
    if ($LASTEXITCODE -ne 0) {
        Write-Mal 'docker compose no pudo arrancar Qdrant.'
        Write-Arreglo 'mira el mensaje de arriba. Si dice que el puerto 6333 está ocupado, cierra el otro Qdrant o ejecuta: docker ps'
        Stop-ConError
    }
    if (Wait-Condicion { Test-Url "$QdrantUrl/readyz" 2 } 60 'Qdrant') {
        Write-Ok "Qdrant listo en $QdrantUrl (panel: $QdrantUrl/dashboard)"
    } else {
        Write-Mal 'Qdrant no quedó listo en 60 segundos.'
        Write-Arreglo 'ejecuta "docker compose logs qdrant" para ver qué pasa.'
        Stop-ConError
    }
}

# ------------------------------------------------------------------ 6. librerías
Write-Paso '6/8' 'Librerías de Python (uv sync)'
& uv sync
if ($LASTEXITCODE -eq 0) {
    Write-Ok 'Librerías al día'
} else {
    Write-Aviso 'uv sync falló. Suele pasar cuando un archivo está en uso (otra ventana del curso, VS Code ejecutando algo…).'
    Write-Info 'Continúo con lo que ya está instalado. Si algo falla luego, cierra las otras ventanas y repite.'
}

# ------------------------------------------------------------------ 7. datos del laboratorio
Write-Paso '7/8' 'Datos de práctica del laboratorio (colección lab_nebula)'
& uv run --no-sync python -m laboratorio.preparar
if ($LASTEXITCODE -eq 0) {
    Write-Ok 'Datos de práctica listos'
} else {
    Write-Aviso 'No pude preparar los datos ahora. Podrás hacerlo desde el Panel de control del laboratorio.'
}

if ($SoloServicios) {
    Write-Host ""
    Write-Ok 'Servicios listos (-SoloServicios: no arranco el laboratorio).'
    Write-Info 'Para abrirlo: uv run laboratorio'
    exit 0
}

# ------------------------------------------------------------------ 8. laboratorio
Write-Paso '8/8' 'Laboratorio visual'
$puerto = if ($env:LAB_PUERTO) { $env:LAB_PUERTO } else { '8000' }
$urlLab = "http://localhost:$puerto/"
if (Test-Url "http://127.0.0.1:$puerto/api/_routers" 2) {
    Write-Ok "El laboratorio ya estaba abierto en $urlLab"
    if (-not $SinNavegador) { Start-Process $urlLab | Out-Null }
    exit 0
}
if ($SinNavegador) { $env:LAB_NO_NAVEGADOR = '1' } else { Remove-Item Env:LAB_NO_NAVEGADOR -ErrorAction SilentlyContinue }
Write-Ok "Arrancando el laboratorio en $urlLab"
Write-Host "    Deja esta ventana abierta mientras lo usas. Para cerrarlo: Ctrl+C aquí, o .\detener.ps1" -ForegroundColor Gray
& uv run --no-sync python -m laboratorio.servidor
exit $LASTEXITCODE
