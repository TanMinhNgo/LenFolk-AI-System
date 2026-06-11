param(
    [int]$Port = 8000,
    [switch]$NoRun
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Resolve-Path (Join-Path $scriptDir "..")
$venvActivate = Join-Path $projectRoot ".venv312\Scripts\Activate.ps1"
$venvPython = Join-Path $projectRoot ".venv312\Scripts\python.exe"
$envFile = Join-Path $scriptDir ".env"

if (-not (Test-Path $venvActivate)) {
    Write-Error "Khong tim thay .venv312. Tao venv312 o thu muc du an truoc."
}

if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        $line = $_.Trim()
        if (-not $line) { return }
        if ($line.StartsWith("#")) { return }
        if ($line -notmatch "=") { return }
        $parts = $line.Split("=", 2)
        $key = $parts[0].Trim()
        $value = $parts[1].Trim()
        if ($key) {
            $existing = Get-Item -Path "Env:$key" -ErrorAction SilentlyContinue
            if (-not $existing) {
                Set-Item -Path "Env:$key" -Value $value
            }
        }
    }
}

if ($env:FFMPEG_BIN) {
    $env:PATH = "$($env:FFMPEG_BIN);$($env:PATH)"
}

if ($NoRun) {
    Write-Output "venv: $venvPython"
    Write-Output "FFMPEG_BIN: $($env:FFMPEG_BIN)"
    Write-Output "PORT: $Port"
    Write-Output "Ready. Use .\start_webhook.ps1 to run uvicorn."
    exit 0
}

& $venvActivate
Push-Location $scriptDir
try {
    & $venvPython -m uvicorn src.webhook:app --host localhost --port $Port --reload
}
finally {
    Pop-Location
}
