# Render a scene:  .\render.ps1 scenes\benchmark.json [-Preview] [-Shot 2] [-Out out\x.mp4]
param([string]$Scene = "scenes\benchmark.json", [switch]$Preview, [int]$Shot = -1, [string]$Out = "")
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) { uv venv --python 3.11 .venv; uv pip install --python .venv -r requirements.txt }
$a = @("render", $Scene)
if ($Preview) { $a += "--preview" }
if ($Shot -ge 0) { $a += @("--shot", $Shot) }
if ($Out) { $a += @("-o", $Out) }
& .venv\Scripts\python.exe -m engine.cli @a
exit $LASTEXITCODE
