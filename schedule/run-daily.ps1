$ErrorActionPreference = "Stop"
$projectRoot = "C:/Users/Nitin/ai-content-agent"
$env:PYTHONUTF8 = "1"
Set-Location $projectRoot
& "$projectRoot\.venv\Scripts\python.exe" cli.py run-daily 2>&1 | Tee-Object -FilePath "$projectRoot\reports\_last-run.log"
