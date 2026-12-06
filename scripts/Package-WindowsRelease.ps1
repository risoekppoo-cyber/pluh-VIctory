<#
.SYNOPSIS
Packages VIctory-Pluh (launcher + runtime + docs) into a portable Windows x86_64 archive.

.DESCRIPTION
Builds VIctory-Pluh.exe via launcher\build.ps1, pairs it with victory-pluh-runtime.exe,
optionally signs both executables with Authenticode (when a PFX certificate is supplied),
runs offline smoke tests on the staged binaries, packs a portable ZIP, and writes
SHA256SUMS.txt.

.EXAMPLE
./scripts/Package-WindowsRelease.ps1 -Version 0.1.0-nightly.20261206.1.1.gabcdef012345 -Channel nightly
./scripts/Package-WindowsRelease.ps1 -Version 0.1.0 -Channel release -BuildRuntime
#>

[CmdletBinding()]
param(
    [string]$Version = '',
    [ValidateSet('ci', 'nightly', 'release')]
    [string]$Channel = 'release',
    [string]$OutDir = '',
    [string]$RuntimeExe = '',
    [string]$SourceCommit = '',
    [switch]$BuildRuntime,
    [string]$SignPfxBase64 = '',
    [string]$SignPfxPassword = '',
    [string]$TimestampUrl = 'http://timestamp.digicert.com'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

if (-not $OutDir) {
    $OutDir = Join-Path $RepoRoot 'dist\release'
}
if (-not $RuntimeExe) {
    $RuntimeExe = Join-Path $RepoRoot 'target\release\victory-pluh-runtime.exe'
}

function Get-WorkspaceVersion {
    param([string]$CargoTomlPath)
    $inWorkspacePackage = $false
    foreach ($line in Get-Content -LiteralPath $CargoTomlPath) {
        $trimmed = $line.Trim()
        if ($trimmed -match '^\[(.+)\]$') {
            $inWorkspacePackage = ($Matches[1] -eq 'workspace.package')
            continue
        }
        if ($inWorkspacePackage -and $trimmed -match '^version\s*=\s*"([^"]+)"') {
            return $Matches[1]
        }
    }
    throw "Could not read [workspace.package].version from $CargoTomlPath."
}

function Test-PeHeader {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Expected executable not found: $Path"
    }
    $info = Get-Item -LiteralPath $Path
    if ($info.Length -lt 1024) {
        throw "Executable is unexpectedly small ($($info.Length) bytes): $Path"
    }
    $bytes = [System.IO.File]::ReadAllBytes($Path)
    if ($bytes[0] -ne 0x4D -or $bytes[1] -ne 0x5A) {
        throw "File does not start with a valid MZ PE header: $Path"
    }
}

function Find-SignTool {
    $cmd = Get-Command signtool.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    $kitsRoot = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\bin'
    if (Test-Path -LiteralPath $kitsRoot) {
        $found = Get-ChildItem -LiteralPath $kitsRoot -Recurse -Filter signtool.exe -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match '\\x64\\signtool\.exe$' } |
            Sort-Object FullName -Descending |
            Select-Object -First 1
        if ($found) { return $found.FullName }
    }
    throw 'signtool.exe was not found on PATH or in Windows Kits\10\bin.'
}

function Invoke-CodeSign {
    param(
        [string[]]$Files,
        [string]$PfxBase64,
        [string]$PfxPassword,
        [string]$TimestampServer
    )
    $signTool = Find-SignTool
    $tempPfx = Join-Path ([System.IO.Path]::GetTempPath()) ("victory-sign-" + [Guid]::NewGuid().ToString('N') + '.pfx')
    try {
        [System.IO.File]::WriteAllBytes($tempPfx, [Convert]::FromBase64String($PfxBase64))
        foreach ($file in $Files) {
            Write-Host "Signing $file"
            & $signTool sign /fd SHA256 /tr $TimestampServer /td SHA256 /f $tempPfx /p $PfxPassword $file
            if ($LASTEXITCODE -ne 0) {
                throw "signtool failed on $file with exit code $LASTEXITCODE."
            }
            $sig = Get-AuthenticodeSignature -FilePath $file
            if ($sig.Status -ne 'Valid') {
                throw "Authenticode verification failed for ${file}: $($sig.Status) ($($sig.StatusMessage))"
            }
        }
    } finally {
        if (Test-Path -LiteralPath $tempPfx) {
            Remove-Item -LiteralPath $tempPfx -Force -ErrorAction SilentlyContinue
        }
    }
}

if (-not $Version) {
    $Version = Get-WorkspaceVersion -CargoTomlPath (Join-Path $RepoRoot 'Cargo.toml')
}

if (-not $SourceCommit) {
    try {
        $SourceCommit = (& git -C $RepoRoot rev-parse HEAD 2>$null).Trim()
    } catch {
        $SourceCommit = 'unknown'
    }
    if (-not $SourceCommit) { $SourceCommit = 'unknown' }
}

if ($BuildRuntime) {
    Write-Host 'Building victory-pluh-runtime (release, locked)...'
    Push-Location $RepoRoot
    try {
        & cargo build --release --locked --bin victory-pluh-runtime
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build failed with exit code $LASTEXITCODE."
        }
    } finally {
        Pop-Location
    }
}

Test-PeHeader -Path $RuntimeExe
$RuntimeExe = (Resolve-Path -LiteralPath $RuntimeExe).Path

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path -LiteralPath $OutDir).Path

$stageParent = Join-Path ([System.IO.Path]::GetTempPath()) ("victory-pluh-stage-" + [Guid]::NewGuid().ToString('N'))
$stageDir = Join-Path $stageParent 'VIctory-Pluh'

try {
    New-Item -ItemType Directory -Force -Path $stageDir | Out-Null

    Write-Host 'Building VIctory-Pluh.exe launcher...'
    & (Join-Path $RepoRoot 'launcher\build.ps1') -OutDir $stageDir

    # Ensure the exact requested runtime binary is staged beside the launcher.
    $stagedRuntime = Join-Path $stageDir 'victory-pluh-runtime.exe'
    Copy-Item -LiteralPath $RuntimeExe -Destination $stagedRuntime -Force

    $stagedLauncher = Join-Path $stageDir 'VIctory-Pluh.exe'
    Test-PeHeader -Path $stagedLauncher
    Test-PeHeader -Path $stagedRuntime

    # Copy documentation, example config, and launch helper script.
    foreach ($file in @('LICENSE', 'README.md', 'victory.example.toml')) {
        $src = Join-Path $RepoRoot $file
        if (Test-Path -LiteralPath $src -PathType Leaf) {
            Copy-Item -LiteralPath $src -Destination (Join-Path $stageDir $file) -Force
        }
    }

    $fidelityScript = Join-Path $RepoRoot 'scripts\Play-SeriesX-Fidelity.ps1'
    if (Test-Path -LiteralPath $fidelityScript -PathType Leaf) {
        $stageScriptsDir = Join-Path $stageDir 'scripts'
        New-Item -ItemType Directory -Force -Path $stageScriptsDir | Out-Null
        Copy-Item -LiteralPath $fidelityScript -Destination (Join-Path $stageScriptsDir 'Play-SeriesX-Fidelity.ps1') -Force
    }

    $signed = $false
    if ($SignPfxBase64 -and $SignPfxPassword) {
        Invoke-CodeSign -Files @($stagedLauncher, $stagedRuntime) `
            -PfxBase64 $SignPfxBase64 `
            -PfxPassword $SignPfxPassword `
            -TimestampServer $TimestampUrl
        $signed = $true
    } elseif ($SignPfxBase64 -or $SignPfxPassword) {
        throw 'Both SignPfxBase64 and SignPfxPassword must be provided together to enable code signing.'
    }

    $buildUtc = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ')
    $buildInfo = @(
        "product=VIctory-Pluh"
        "version=$Version"
        "channel=$Channel"
        "target=windows-x86_64"
        "commit=$SourceCommit"
        "built_utc=$buildUtc"
        "signed=$($signed.ToString().ToLowerInvariant())"
    ) -join "`n"
    [System.IO.File]::WriteAllText((Join-Path $stageDir 'BUILD-INFO.txt'), $buildInfo + "`n", [System.Text.UTF8Encoding]::new($false))

    # Offline smoke tests against the staged runtime binary.
    Write-Host 'Running offline smoke tests on staged binaries...'
    & $stagedRuntime --version | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "victory-pluh-runtime --version failed ($LASTEXITCODE)." }
    & $stagedRuntime --help | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "victory-pluh-runtime --help failed ($LASTEXITCODE)." }
    & $stagedRuntime config | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "victory-pluh-runtime config failed ($LASTEXITCODE)." }

    $assetName = switch ($Channel) {
        'nightly' { "victory-pluh-$Version-windows-x86_64-nightly.zip" }
        'ci'      { "victory-pluh-$Version-windows-x86_64-ci.zip" }
        default   { "victory-pluh-$Version-windows-x86_64.zip" }
    }
    $zipPath = Join-Path $OutDir $assetName
    if (Test-Path -LiteralPath $zipPath) {
        Remove-Item -LiteralPath $zipPath -Force
    }

    Write-Host "Creating archive $zipPath..."
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $stageParent,
        $zipPath,
        [System.IO.Compression.CompressionLevel]::Optimal,
        $false
    )

    # Verify archive structure before publishing/hashing.
    $archive = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
    try {
        $entryNames = @($archive.Entries | ForEach-Object { $_.FullName -replace '\\', '/' })
        foreach ($required in @('VIctory-Pluh/VIctory-Pluh.exe', 'VIctory-Pluh/victory-pluh-runtime.exe', 'VIctory-Pluh/BUILD-INFO.txt')) {
            if ($entryNames -notcontains $required) {
                throw "Packaged zip is missing required entry: $required"
            }
        }
    } finally {
        $archive.Dispose()
    }

    $zipSha256 = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $zipSize = (Get-Item -LiteralPath $zipPath).Length

    $checksumsPath = Join-Path $OutDir 'SHA256SUMS.txt'
    $checksumLine = "$zipSha256  $assetName`n"
    [System.IO.File]::WriteAllText($checksumsPath, $checksumLine, [System.Text.UTF8Encoding]::new($false))

    Write-Host "Packaged $assetName ($zipSize bytes, sha256=$zipSha256, signed=$signed)"

    if ($env:GITHUB_OUTPUT) {
        [string[]]$outputLines = @(
            "asset=$assetName"
            "zip_path=$zipPath"
            "zip_sha256=$zipSha256"
            "zip_size=$zipSize"
            "signed=$($signed.ToString().ToLowerInvariant())"
            "checksums_path=$checksumsPath"
        )
        [System.IO.File]::AppendAllLines($env:GITHUB_OUTPUT, $outputLines, [System.Text.UTF8Encoding]::new($false))
    }

    [PSCustomObject]@{
        Asset         = $assetName
        ZipPath       = $zipPath
        ZipSha256     = $zipSha256
        ZipSize       = $zipSize
        Signed        = $signed
        ChecksumsPath = $checksumsPath
    }
} finally {
    if (Test-Path -LiteralPath $stageParent) {
        Remove-Item -LiteralPath $stageParent -Recurse -Force -ErrorAction SilentlyContinue
    }
}
