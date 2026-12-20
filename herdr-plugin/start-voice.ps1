# herdr startup hook: run the voice bridge in the pane labeled "voice", creating one if needed.
$ErrorActionPreference = 'Stop'
$herdr = if ($env:HERDR_BIN_PATH) { $env:HERDR_BIN_PATH } else { 'herdr' }
$root = Split-Path $PSScriptRoot -Parent
$runner = Join-Path $root 'run.ps1'

# Already running (the hook also fires on a live handoff)?
$running = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -like '*-m voicecontrol.main*' }
if ($running) {
    Write-Output "voice bridge already running (pid $($running[0].ProcessId))"
    exit 0
}

$pane = (& $herdr pane list | ConvertFrom-Json).result.panes |
    Where-Object { $_.label -eq 'voice' } | Select-Object -First 1
if ($pane) {
    $paneId = $pane.pane_id
} else {
    $created = (& $herdr workspace create --cwd $root --label voice --no-focus | ConvertFrom-Json).result
    $paneId = $created.root_pane.pane_id
    & $herdr pane rename $paneId voice | Out-Null
}

& $herdr pane run $paneId "& '$runner'" | Out-Null
Write-Output "voice bridge started in pane $paneId"
