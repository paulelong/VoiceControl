# Start the voice bridge. Run it in its own herdr pane (or any terminal).
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) {
    $uv = "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe"
}
Set-Location $PSScriptRoot
& $uv run --quiet python -X utf8 -m voicecontrol.main @args
