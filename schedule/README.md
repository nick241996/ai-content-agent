# Windows Task Scheduler Integration

Local automation for the AI Content Agent — runs `cli.py run-daily` every morning at 8:00 AM local time via Windows Task Scheduler. No GitHub Actions required.

## Install

Run this once, in an **Administrator** PowerShell window:

```powershell
powershell -ExecutionPolicy Bypass -File .\schedule\install-scheduled-task.ps1
```

The installer registers a task named **"AI Content Agent - Daily Run"** and prints the next run time when it finishes.

## What runs each morning

At 8:00 AM local time, Windows executes `schedule/run-daily.ps1`, which:

1. Activates the project's `.venv` Python
2. Runs `python cli.py run-daily`
3. Produces `reports/YYYY-MM-DD.md`
4. Pushes new ideas into Airtable as Draft rows

All output (stdout + stderr) is captured to:

```
C:/Users/Nitin/ai-content-agent/reports/_last-run.log
```

**Check this log first** if the daily report doesn't appear — silent failures land here.

## Behavior

- Runs on battery power (won't skip if unplugged).
- Requires network — will wait for connectivity.
- `StartWhenAvailable` is on, so a missed run (laptop asleep at 8am) catches up when the machine wakes.
- Re-running the installer safely overwrites the existing task (`-Force`).

## Change the time

Edit the trigger line in `install-scheduled-task.ps1`:

```powershell
$Trigger = New-ScheduledTaskTrigger -Daily -At 8:00AM
```

Change `8:00AM` to the desired time, then re-run the installer.

## Uninstall

```powershell
powershell -ExecutionPolicy Bypass -File .\schedule\uninstall-scheduled-task.ps1
```

## Verify manually

Open Task Scheduler (`taskschd.msc`), find **"AI Content Agent - Daily Run"**, right-click → **Run**. Then check `reports/_last-run.log`.
