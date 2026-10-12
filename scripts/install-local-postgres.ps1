$ErrorActionPreference = 'Stop'
$ragRoot = Split-Path -Parent $PSScriptRoot
$ragBootstrap = Join-Path $ragRoot 'data\runtime\bootstrap'
$ragRuntime = Join-Path $ragRoot 'data\runtime\postgres'
$ragMambaCache = Join-Path $ragRoot 'data\runtime\mamba-cache'
New-Item -ItemType Directory -Force -Path $ragBootstrap | Out-Null
$ragMamba = Join-Path $ragBootstrap 'Library\bin\micromamba.exe'
if (-not (Test-Path -LiteralPath $ragMamba)) {
    $ragArchive = Join-Path $ragBootstrap 'micromamba.tar.bz2'
    Invoke-WebRequest -Uri 'https://micro.mamba.pm/api/micromamba/win-64/latest' -OutFile $ragArchive
    tar -xf $ragArchive -C $ragBootstrap
    if ($LASTEXITCODE -ne 0) { throw 'Micromamba extraction failed' }
}
& $ragMamba --no-rc --root-prefix $ragMambaCache create --prefix $ragRuntime --override-channels -c conda-forge 'postgresql=16.15' 'pgvector=0.8.6' -y
if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL runtime installation failed' }
& $ragMamba --no-rc --root-prefix $ragMambaCache list --prefix $ragRuntime --explicit | Set-Content -LiteralPath (Join-Path $ragRoot 'data\runtime\postgres-packages.txt') -Encoding utf8
Push-Location $ragRoot
try {
    & '.\.venv\Scripts\python.exe' -m raglab local-db setup
    if ($LASTEXITCODE -ne 0) { throw 'Local database setup failed' }
} finally { Pop-Location }
