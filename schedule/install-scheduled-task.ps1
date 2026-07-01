#Requires -RunAsAdministrator
$ErrorActionPreference = "Stop"

$TaskName    = "AI Content Agent - Daily Run"
$ScriptPath  = Join-Path $PSScriptRoot "run-daily.ps1"
$ScriptPath  = (Resolve-Path $ScriptPath).Path

if (-not (Test-Path $ScriptPath)) {
    Write-Error "Could not find run-daily.ps1 at $ScriptPath"
    exit 1
}

Write-Host "Installing scheduled task '$TaskName'..."
Write-Host "Script path: $ScriptPath"

$Action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$ScriptPath`""

$Trigger = New-ScheduledTaskTrigger -Daily -At 8:00AM

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -RunOnlyIfNetworkAvailable `
    -StartWhenAvailable

$Principal = New-ScheduledTaskPrincipal `
    -UserId $env:USERNAME `
    -LogonType Interactive `
    -RunLevel Highest

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Principal $Principal `
    -Description "Runs the AI Content Agent daily pipeline (ideate + score + Airtable push) at 8am local time." `
    -Force | Out-Null

$Task = Get-ScheduledTask -TaskName $TaskName
$Info = $Task | Get-ScheduledTaskInfo

Write-Host ""
Write-Host "Installed successfully."
Write-Host "Task name:     $TaskName"
Write-Host "State:         $($Task.State)"
Write-Host "Next run time: $($Info.NextRunTime)"
Write-Host ""
Write-Host "Log will be written to: C:/Users/Nitin/ai-content-agent/reports/_last-run.log"
