$path='D:\Aurora_Cloud_Backup_20261106'
if (-not (Test-Path -LiteralPath $path)) { throw 'Backup folder is not yet available.' }
Start-Process -FilePath explorer.exe -ArgumentList $path
