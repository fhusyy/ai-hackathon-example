# Бенч на Windows без Docker: llama-server той же версии, что в базовом образе, 4 потока.
# Пример: .\scripts\local_bench.ps1 -Model models\model.gguf -Limit 30 -FewShot 1
# Флаги llama-server сверх тех, что в docker/entrypoint.sh: -ServerArgs '--spec-type','ngram-simple' или $env:LLAMA_ARGS
param(
    [Parameter(Mandatory = $true)][string]$Model,
    [int]$Limit = 0,
    [int]$FewShot = 1,
    [int]$Threads = 4,
    [string]$LlamaTag = 'b13075',
    [string[]]$ServerArgs = @()
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$tools = Join-Path $root 'tools\llama'
$server = Get-ChildItem $tools -Recurse -Filter 'llama-server.exe' -ErrorAction SilentlyContinue | Select-Object -First 1

if (-not $server) {
    New-Item -ItemType Directory -Force $tools | Out-Null
    $zip = Join-Path $tools "llama-$LlamaTag.zip"
    $url = "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaTag/llama-$LlamaTag-bin-win-cpu-x64.zip"
    Write-Host "Скачиваю llama.cpp $LlamaTag"
    Invoke-WebRequest $url -OutFile $zip
    Expand-Archive $zip -DestinationPath $tools -Force
    $server = Get-ChildItem $tools -Recurse -Filter 'llama-server.exe' | Select-Object -First 1
}

# как в docker/entrypoint.sh: без -ServerArgs флаги берутся из LLAMA_ARGS
if (-not $ServerArgs -and $env:LLAMA_ARGS) { $ServerArgs = $env:LLAMA_ARGS.Trim() -split '\s+' }
$modelPath = (Resolve-Path $Model).Path
$launchArgs = @('-m', "`"$modelPath`"", '--host', '127.0.0.1', '--port', '8081',
    '-t', $Threads, '-tb', $Threads, '-c', '4096', '-np', '1') + $ServerArgs
Write-Host "llama-server $($launchArgs -join ' ')"
$proc = Start-Process $server.FullName -PassThru -WindowStyle Hidden -ArgumentList $launchArgs

try {
    $ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        try { Invoke-RestMethod 'http://127.0.0.1:8081/health' -TimeoutSec 1 | Out-Null; $ready = $true; break }
        catch { Start-Sleep -Seconds 1 }
    }
    if (-not $ready) { throw 'llama-server не поднялся за 90 секунд' }

    $env:TUTOR_BACKEND = 'llamacpp'
    $env:LLAMA_URL = 'http://127.0.0.1:8081'
    $env:FEWSHOT_K = "$FewShot"
    $env:PYTHONIOENCODING = 'utf-8'
    $benchArgs = @('-m', 'bench.run_bench', '--csv', 'data/check.csv', '--examples', '2')
    if ($Limit -gt 0) { $benchArgs += @('--limit', "$Limit") }
    # сервис пишет предупреждения в stderr; в Windows PowerShell 5.1 при 'Stop' это обрывает бенч
    $ErrorActionPreference = 'Continue'
    Push-Location $root
    $python = Join-Path $root '.venv\Scripts\python.exe'
    if (-not (Test-Path $python)) { $python = 'python' }
    try { & $python @benchArgs } finally { Pop-Location }
}
finally {
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
}
