# Puts the finished programs, the page and all licences into dist/reflexwright-windows-x64.zip.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$folder = "$root/dist/reflexwright-windows-x64"
if (Test-Path $folder) { Remove-Item $folder -Recurse -Force }
New-Item -ItemType Directory -Force "$folder/licences" | Out-Null
Copy-Item "$root/target/release/reflexwright.exe", "$root/target/release/reflex.exe", "$root/LICENSE" $folder
Copy-Item "$root/crates/ui/assets/Inter-OFL.txt", "$root/THIRD-PARTY.md" "$folder/licences"
$text = @'
Reflexwright 0.1.0

reflexwright.exe   the program with a window
reflex.exe         the same without a window: reflex --help

Click one of the four examples on the first page, then press Train (F5).
More: https://github.com/diellirexhaj/reflexwright
'@
Set-Content "$folder/README.txt" $text -Encoding utf8
$zip = "$folder.zip"
if (Test-Path $zip) { Remove-Item $zip }
# Compress-Archive writes backslashes into the names, which other systems do not understand.
& "$env:SystemRoot\System32\tar.exe" -a -c -f $zip -C "$root/dist" "reflexwright-windows-x64"
Get-Item $zip | Select-Object Name, Length
