# Opens the moment editor in your browser. Close this window to stop it.
Set-Location $PSScriptRoot
Start-Process "http://localhost:8010"
& .venv\Scripts\python -m engine.server
