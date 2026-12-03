<#
.SYNOPSIS
Builds VIctory-Pluh.exe and stages it with the runtime in dist\VIctory-Pluh.

.DESCRIPTION
Compiles launcher\Launcher.cs with the .NET Framework 4.x C# compiler that ships
with Windows. Nothing needs to be installed. If target\release\victory-pluh-runtime.exe
exists, the script copies it next to the launcher so the folder is ready to run.
Build the runtime first with:

    cargo build --release --locked --bin victory-pluh-runtime

.EXAMPLE
./launcher/build.ps1
./launcher/build.ps1 -OutDir D:\Games\VIctory-Pluh
#>

[CmdletBinding()]
param(
    [string]$OutDir = (Join-Path $PSScriptRoot '..\dist\VIctory-Pluh')
)

$ErrorActionPreference = 'Stop'

$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path $csc)) {
    throw "The .NET Framework 4.x C# compiler was not found at $csc."
}

New-Item -ItemType Directory -Force $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path
$launcher = Join-Path $OutDir 'VIctory-Pluh.exe'

& $csc /nologo /target:winexe /platform:x64 /optimize+ "/out:$launcher" `
    /reference:System.dll /reference:System.Core.dll /reference:System.Drawing.dll `
    /reference:System.Windows.Forms.dll /reference:System.Xml.Linq.dll `
    (Join-Path $PSScriptRoot 'Launcher.cs')
if ($LASTEXITCODE -ne 0) { throw "csc failed with exit code $LASTEXITCODE." }
Write-Host "Built $launcher"

$runtime = Join-Path $PSScriptRoot '..\target\release\victory-pluh-runtime.exe'
if (Test-Path $runtime) {
    Copy-Item $runtime $OutDir -Force
    Write-Host "Copied victory-pluh-runtime.exe to $OutDir"
} else {
    Write-Warning 'target\release\victory-pluh-runtime.exe not found. Build the runtime, then rerun this script or copy it beside the launcher.'
}
