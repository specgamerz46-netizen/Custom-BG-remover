$AppDir = Split-Path -Parent $PSScriptRoot
$Launcher = Join-Path $AppDir "Launch CustomBG.bat"
$Desktop = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $Desktop "CustomBG Studio.lnk"

$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $Launcher
$Shortcut.WorkingDirectory = $AppDir
$Shortcut.Description = "CustomBG Studio — Local AI Custom Background Remover"
$Shortcut.WindowStyle = 7
$Shortcut.Save()

Write-Host "[OK] Created Desktop shortcut: $ShortcutPath"
