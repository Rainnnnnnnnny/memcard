param(
    [string]$OutDir = (Join-Path $env:TEMP "memcard_codex_ab"),
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"

$KitDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $PythonExe) {
    $RepoRoot = Split-Path -Parent (Split-Path -Parent $KitDir)
    $VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    $PythonExe = if (Test-Path $VenvPython) { $VenvPython } else { "python" }
}
$TemplateDir = Join-Path $KitDir "template"

if (-not (Test-Path $TemplateDir)) {
    throw "Template directory not found: $TemplateDir"
}

if (Test-Path $OutDir) {
    Write-Host "Cleaning previous A/B run directory: $OutDir" -ForegroundColor Yellow
    Remove-Item -Recurse -Force $OutDir
}
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

function Initialize-AbRepo {
    param([string]$TargetDir)

    Copy-Item -Path $TemplateDir -Destination $TargetDir -Recurse -Force

    # Generate a deterministic ~560-line realistic diagnostic JSONL fixture (builds real tool noise in T7-T10)
    $FixtureGen = Join-Path $KitDir "generate_fixture.py"
    & $PythonExe $FixtureGen $TargetDir
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to generate fixture JSONL in $TargetDir"
    }

    # Verify git availability and initialize an isolated Git repository
    $gitCmd = Get-Command git -ErrorAction SilentlyContinue
    if ($null -eq $gitCmd) {
        throw "git was not found on PATH. Please run this script from a normal Windows PowerShell terminal with Git installed."
    }

    Push-Location $TargetDir
    try {
        git init -b main | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "git init failed" }
        git config user.name "AB Tester"
        git config user.email "ab@example.local"
        git add .
        git commit -m "chore: starter taskpulse v0.1.0" | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "git commit failed" }
    } finally {
        Pop-Location
    }

    # Verify starter pytest passes cleanly
    $env:PYTHONPATH = $TargetDir
    & $PythonExe -m pytest (Join-Path $TargetDir "tests") -q
    if ($LASTEXITCODE -ne 0) {
        throw "Starter pytest failed in $TargetDir"
    }
}

$CtrlDir = Join-Path $OutDir "ab_ctrl"
$ExpDir = Join-Path $OutDir "ab_exp"

Write-Host "Creating Control repo: $CtrlDir" -ForegroundColor Cyan
Initialize-AbRepo -TargetDir $CtrlDir

Write-Host "Creating Experiment repo: $ExpDir" -ForegroundColor Cyan
Initialize-AbRepo -TargetDir $ExpDir

Write-Host ""
Write-Host "A/B test repos ready!" -ForegroundColor Green
Write-Host "  Control    (Native Codex)       : $CtrlDir"
Write-Host "  Experiment (Codex + MemCard)    : $ExpDir"
Write-Host "  Prompt Script                   : $(Join-Path $KitDir 'PROMPTS.md')"
Write-Host "  Runbook                         : $(Join-Path $KitDir 'README.md')"
