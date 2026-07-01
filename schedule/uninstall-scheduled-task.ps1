$ErrorActionPreference = "Stop"

$TaskName = "AI Content Agent - Daily Run"

try {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Removed scheduled task '$TaskName'."
} catch {
    Write-Warning "Could not remove task '$TaskName'. It may not exist. Error: $($_.Exception.Message)"
}
