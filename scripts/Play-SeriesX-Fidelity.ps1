<#
.SYNOPSIS
Launches the stock Series X 4K output with the measured VRAM settings for the RTX 5080.

.DESCRIPTION
The runtime reads saved F1 settings before applying launch defaults. The script
reports saved graphics selections when present. Change a saved choice in F1 and
restart from the menu to apply it. For a controlled run with the launch
options, pass -IgnoreSavedSettings.

The Series X benchmark initialized Streamline but recorded no DLSS upscale calls.
DLSS and frame generation are requests to the runtime. The measured profile
used the runtime's ambient-light fallback. Full BVH ray tracing is an
experimental F1 setting.

.EXAMPLE
./scripts/Play-SeriesX-Fidelity.ps1 -GameExe 'D:\Games\title.exe' -DryRun
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string]$GameExe,

    [string]$RuntimeExe,

    [string]$StreamlineDir,

    [ValidateSet('off', 'performance', 'balanced', 'quality', 'dlaa')]
    [string]$Dlss = 'performance',

    [ValidateSet(0, 2, 3, 4, 5, 6)]
    [int]$FrameGen = 0,

    [ValidateRange(1, 1000)]
    [int]$Fps = 1000,

    [switch]$OrderedDlssPlanes,

    [switch]$RestoreWave64Shaders,

    # 44 more water programs in the paired form (VICTORY_PAIRED_WATER=1, off by default).
    [switch]$PairedWater,

    [switch]$IgnoreSavedSettings,

    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$Dlss = $Dlss.ToLowerInvariant()
if (-not $RuntimeExe) {
    $release = Join-Path $PSScriptRoot '..\target\release\victory-pluh-runtime.exe'
    $RuntimeExe = if (Test-Path -LiteralPath $release -PathType Leaf) {
        $release
    } else {
        Join-Path $PSScriptRoot '..\target\diag\victory-pluh-runtime.exe'
    }
}

$argsList = @('play', $GameExe, '--res', '4k', '--rtx5080', '--dlss', $Dlss, '--fg-type', 'dlss', '--fps', "$Fps")
if ($FrameGen -gt 0) {
    $argsList += @('--framegen', "$FrameGen")
}
if ($IgnoreSavedSettings) {
    $argsList += '--ignore-saved-settings'
}

# Matches the renderer switches in the exp25-seriesx-4k-safe measurement.
$switches = @(
    'BUILD_NAME=VIctory-Pluh',
    'PLUH_WATER_LAYOUT=1',
    'STREAMLINE_PRESENT=1',
    'D3D12_DRED=light',
    'RELAY_COPY=1',
    'WINDOWS_BAR_MB=512',
    'FRONT_FAST=1',
    'BAR_POOL_FIT=1',
    'NOTES_QUICK=1',
    'PLUH_COMPARE_BATCH=1',
    'RESIDENCY_POOL=1',
    'HEAP_SYNC_FAST=1',
    'SUBMIT_FAST=1',
    'WC_NO_BACK=1',
    'WC_NO_BACK_MIN_KB=64',
    'REFRESH_NAMED=1',
    'FAST_PREP=1',
    'TABLE_MEMO=1',
    'LIST_HOLD=1',
    'HELPER_PRIORITY=1',
    'JOIN_PARTS=4',
    'JOIN_LISTS=32',
    'PLACED_ORDER=1',
    'PLACED_READS=1',
    'LATE_WAIT_LISTS=512',
    'SEND_BAR=1',
    'INDIRECT_BATCH=2',
    'SPLIT_DISPATCH=1',
    'WIDE_THREADS=5',
    'THIN_THREADS=4',
    'AHEAD_GAP_KB=512',
    'SYNC_JOIN=1',
    'ECL_JOIN=1',
    'ASYNC_SEND=1',
    'SUBMIT_FRAMES=1',
    'ASYNC_SWEEP=0'
)
if ($OrderedDlssPlanes) {
    $switches += 'DLSS_ORDERED_PLANES=1'
}
if ($RestoreWave64Shaders) {
    $switches += 'WAVE_PAIRS_ONE=1'
}
if ($PairedWater) {
    $switches += 'PAIRED_WATER=1'
}
foreach ($setting in $switches) {
    $argsList += @('--set', "VICTORY_$setting")
}

$runtimeHome = $env:VICTORY_HOME
if (-not $runtimeHome) {
    $runtimeHome = Join-Path $env:LOCALAPPDATA 'victory'
}
$menuFile = Join-Path $runtimeHome 'victory-settings.txt'
if (-not $IgnoreSavedSettings -and (Test-Path -LiteralPath $menuFile -PathType Leaf)) {
    $saved = [ordered]@{}
    foreach ($line in Get-Content -LiteralPath $menuFile) {
        if ($line -cmatch '^\s*VICTORY_MENU_(CONSOLE|DLSS|S_RES|FRAMEGEN|FG_TYPE|FPS)\s*=(.*)$') {
            $saved[$Matches[1]] = $Matches[2].Trim()
        }
    }
    if ($saved.Count -gt 0) {
        $choices = @($saved.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ', '
        Write-Warning "Saved F1 settings take precedence over launch defaults ($choices). Change them in F1 and restart from the menu."
    }
}

if ($DryRun) {
    if ($StreamlineDir) {
        Write-Output "Streamline directory for this launch: $StreamlineDir"
    }
    $quoted = @($RuntimeExe) + $argsList | ForEach-Object { "'" + $_.Replace("'", "''") + "'" }
    Write-Output ('& ' + ($quoted -join ' '))
    return
}

if (-not (Test-Path -LiteralPath $RuntimeExe -PathType Leaf)) {
    throw "Runtime executable not found at $RuntimeExe. Build it or pass -RuntimeExe."
}
if (-not (Test-Path -LiteralPath $GameExe -PathType Leaf)) {
    throw "Title executable not found at $GameExe."
}
if ($StreamlineDir -and -not (Test-Path -LiteralPath (Join-Path $StreamlineDir 'sl.interposer.dll') -PathType Leaf)) {
    throw "Streamline interposer not found in $StreamlineDir."
}

$previousStreamlineDir = $env:VICTORY_STREAMLINE_DIR
try {
    if ($StreamlineDir) {
        $env:VICTORY_STREAMLINE_DIR = (Resolve-Path -LiteralPath $StreamlineDir).ProviderPath
    }
    & (Resolve-Path -LiteralPath $RuntimeExe).ProviderPath @argsList
    $runtimeExitCode = $LASTEXITCODE
} finally {
    if ($StreamlineDir) {
        $env:VICTORY_STREAMLINE_DIR = $previousStreamlineDir
    }
}
exit $runtimeExitCode
