# Hackathon Simulation Startup Script
# Starts Ollama on port 11435 (bypasses stuck SYSTEM Ollama on 11434) and runs simulation

Write-Host "=== Hackathon Fire Simulation Startup ===" -ForegroundColor Cyan

# Step 1: Ensure fresh Ollama on port 11435
$ollamaRunning = $false
try {
    $r = Invoke-WebRequest -Uri "http://localhost:11435/api/version" -TimeoutSec 5 -UseBasicParsing -ErrorAction Stop
    Write-Host "Ollama already running on port 11435 (version: $($r.Content))" -ForegroundColor Green
    $ollamaRunning = $true
} catch {}

if (-not $ollamaRunning) {
    Write-Host "Starting Ollama on port 11435..." -ForegroundColor Yellow
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = "E:\masa-agi-hybrid\ollama-app\ollama.exe"
    $psi.Arguments = "serve"
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.EnvironmentVariables["OLLAMA_HOST"] = "127.0.0.1:11435"
    $psi.EnvironmentVariables["OLLAMA_MODELS"] = "E:\masa-agi-hybrid\ollama-app\.ollama\models"
    $proc = [System.Diagnostics.Process]::Start($psi)
    Write-Host "Ollama started (PID: $($proc.Id)). Waiting for API..." -ForegroundColor Yellow

    $ready = $false
    for ($i = 0; $i -lt 10; $i++) {
        Start-Sleep -Seconds 1
        try {
            $r = Invoke-WebRequest -Uri "http://localhost:11435/api/version" -TimeoutSec 3 -UseBasicParsing -ErrorAction Stop
            Write-Host "Ollama ready on port 11435" -ForegroundColor Green
            $ready = $true
            break
        } catch {}
    }
    if (-not $ready) {
        Write-Host "ERROR: Ollama failed to start on port 11435. Check the binary at E:\masa-agi-hybrid\ollama-app\ollama.exe" -ForegroundColor Red
        exit 1
    }
}

# Step 2: Run simulation (model warmup is built into main.py)
Write-Host ""
Write-Host "Starting simulation (model warmup ~40-90s, then ~10-15 min for 90 steps)..." -ForegroundColor Cyan
Write-Host "Target: 15/15 agents evacuate to left_bar" -ForegroundColor Cyan
Write-Host ""

Set-Location "E:\masa-agi-hybrid\2d-multi-places-simulation-on-fire"
$startTime = Get-Date
python -X utf8 main.py --config config.yaml

$elapsed = (Get-Date) - $startTime
Write-Host ""
Write-Host "=== Simulation complete in $([math]::Round($elapsed.TotalMinutes, 1)) minutes ===" -ForegroundColor Green
Write-Host "Results in: output\ directory" -ForegroundColor Green
