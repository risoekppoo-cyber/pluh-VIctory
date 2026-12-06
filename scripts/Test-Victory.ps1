<#
.SYNOPSIS
Hardened, self-verifying test and benchmark runner for VIctory-Pluh.

.DESCRIPTION
Prevents the recurring test-harness failures observed in project history:
  1. Machine-wide named OS Mutex + lockfile so two agents never collide on the GPU.
  2. Pre-flight guards for free disk (C:), available commit memory, competing CPU,
     hard page-ins/sec, and conflicting processes (other runtimes, Ghidra, cargo).
  3. Checks docs/rejected-experiments.json and refuses known dead ends unless -AllowRejected.
  4. Passes overrides via --set-file (JSON/KEY=VALUE) and repeated --drop flags (never
     PowerShell -File comma-joined strings), verifies --print-effective-switches before
     launch, and asserts line 1 of the runtime log echoes every requested override.
  5. Separates -Mode timing (zero PNG capture I/O, VICTORY_FRAME_LOG_PICTURE=1) from
     -Mode visual, caps capture scratchpad disk usage, and supports -NonIntrusive
     (VICTORY_HIDDEN_WINDOW=1 + VICTORY_BLOCK_PHYSICAL_INPUT=1).
  6. Enforces a clean shutdown deadline + watchdog so no orphaned 26 GB process remains,
     and validates scene draw-count range to catch stuck-at-menu/window drift.

.EXAMPLE
./scripts/Test-Victory.ps1 -GameExe 'D:\Games\title.exe' -Label flicker-check -Mode timing -NonIntrusive -DryRun
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string]$GameExe,

    [string]$Label = 'run',

    [ValidateSet('timing', 'visual')]
    [string]$Mode = 'timing',

    [ValidateSet('series-x', 'series-s')]
    [string]$Console = 'series-x',

    [ValidateSet('off', 'performance', 'balanced', 'quality', 'dlaa')]
    [string]$Dlss = 'quality',

    [ValidateSet(0, 2, 3, 4, 5, 6)]
    [int]$FrameGen = 0,

    [ValidateRange(1, 1000)]
    [int]$Fps = 1000,

    [string]$RuntimeExe,

    [string]$StreamlineDir,

    # Overrides as a hashtable (@{ KEY = 'VAL' } when invoked with &) OR KEY=VALUE string(s).
    # For multiple overrides via `powershell -File`, prefer -SetFile <overrides.json>.
    [object]$Set = $null,

    # Optional KEY=VALUE or JSON file of additional overrides
    [string]$SetFile,

    # Switch names to drop from defaults/preset (passed individually via --drop)
    [string[]]$Drop = @(),

    # Optional VICTORY_KEYS_FILE path for scripted input
    [string]$KeysFile,

    [switch]$Rtx5080,

    [switch]$NonIntrusive,

    [switch]$VirtualMenuKeys,

    [switch]$AllowRejected,

    [switch]$SkipResourceGuards,

    [ValidateRange(10, 1800)]
    [int]$ShutdownSeconds = 180,

    [double]$MinDiskGb = 15.0,

    [double]$MinFreeCommitGb = 24.0,

    [double]$MaxCompetingCpuPct = 12.0,

    [double]$MaxPagesInPerSec = 500.0,

    [double]$MaxCaptureGb = 2.0,

    [int]$MinExpectedDraws = 0,

    [int]$WaitLockSeconds = 0,

    [string]$OutDir,

    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).ProviderPath
$rejectedPath = Join-Path $repoRoot 'docs\rejected-experiments.json'

function Normalize-SwitchKey {
    param([Parameter(Mandatory)][string]$Name)
    $trimmed = $Name.Trim()
    if ($trimmed -match '[,;\s]') {
        throw "Invalid switch name '$Name': contains comma/semicolon/whitespace (do not pass comma-joined lists)."
    }
    if ($trimmed -cmatch '^VICTORY_VICTORY_') {
        throw "Invalid double-prefixed switch '$trimmed'."
    }
    if (-not $trimmed.StartsWith('VICTORY_')) {
        $trimmed = "VICTORY_$trimmed"
    }
    if ($trimmed -cnotmatch '^VICTORY_[A-Z0-9_]+$') {
        throw "Invalid switch name '$trimmed': expected VICTORY_[A-Z0-9_]+."
    }
    return $trimmed
}

function Load-SetFile {
    param([string]$Path)
    $result = [ordered]@{}
    if (-not $Path) { return $result }
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "SetFile not found: $Path"
    }
    $raw = Get-Content -LiteralPath $Path -Raw -Encoding UTF8
    $trimmed = $raw.Trim()
    if ($trimmed.StartsWith('{')) {
        $obj = $trimmed | ConvertFrom-Json
        foreach ($prop in $obj.PSObject.Properties) {
            $k = Normalize-SwitchKey $prop.Name
            $result[$k] = [string]$prop.Value
        }
    } else {
        foreach ($line in ($raw -split "`r?`n")) {
            $l = $line.Trim()
            if (-not $l -or $l.StartsWith('#')) { continue }
            $idx = $l.IndexOf('=')
            if ($idx -lt 1) { throw "Malformed line in SetFile '$Path': $l" }
            $k = Normalize-SwitchKey $l.Substring(0, $idx)
            $v = $l.Substring($idx + 1).Trim()
            $result[$k] = $v
        }
    }
    return $result
}

function Test-RejectedSwitches {
    param(
        [System.Collections.IDictionary]$EffectiveOverrides,
        [string]$LedgerPath,
        [bool]$Allow
    )
    if (-not (Test-Path -LiteralPath $LedgerPath -PathType Leaf)) { return }
    $ledger = Get-Content -LiteralPath $LedgerPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $hits = @()
    foreach ($entry in $ledger.entries) {
        $sw = [string]$entry.switch
        if ($EffectiveOverrides.Contains($sw)) {
            $val = ([string]$EffectiveOverrides[$sw]).Trim().ToLowerInvariant()
            $bad = @($entry.bad_values | ForEach-Object { ([string]$_).ToLowerInvariant() })
            if ($bad -contains $val) {
                $hits += "${sw}=${val} (rejected $($entry.date): $($entry.reason))"
            }
        }
    }
    if ($hits.Count -gt 0) {
        $msg = "Requested switch(es) match docs/rejected-experiments.json:`n  - " + ($hits -join "`n  - ")
        if ($Allow) {
            Write-Warning "$msg`nProceeding because -AllowRejected was specified."
        } else {
            throw "$msg`nPass -AllowRejected to override."
        }
    }
}

function Prune-ScratchCaptures {
    param([string]$RootDir, [double]$MaxGb)
    if (-not (Test-Path -LiteralPath $RootDir -PathType Container)) { return }
    $limitBytes = [int64]($MaxGb * 1GB)
    $dirs = Get-ChildItem -LiteralPath $RootDir -Directory | Sort-Object LastWriteTime
    $sized = @()
    [int64]$total = 0
    foreach ($d in $dirs) {
        $bytes = (Get-ChildItem -LiteralPath $d.FullName -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
        if (-not $bytes) { $bytes = 0 }
        $total += [int64]$bytes
        $sized += [PSCustomObject]@{ Dir = $d; Bytes = [int64]$bytes }
    }
    foreach ($item in $sized) {
        if ($total -le $limitBytes) { break }
        Write-Warning ("Pruning old scratch capture {0} ({1:N2} GB) to stay under {2:N2} GB cap." -f $item.Dir.Name, ($item.Bytes / 1GB), $MaxGb)
        Remove-Item -LiteralPath $item.Dir.FullName -Recurse -Force -ErrorAction SilentlyContinue
        $total -= $item.Bytes
    }
}

function Assert-HostResources {
    param(
        [string]$RunMode,
        [double]$MinDiskGbVal,
        [double]$MinFreeCommitGbVal,
        [double]$MaxCpuPct,
        [double]$MaxPagesSec
    )
    # 1. Disk headroom on C:
    $drive = Get-PSDrive -Name C
    $freeGb = [math]::Round($drive.Free / 1GB, 2)
    if ($freeGb -lt $MinDiskGbVal) {
        throw "Pre-flight FAILED: C: has only $freeGb GB free (minimum required: $MinDiskGbVal GB). Clean old captures or target/ dirs first."
    }

    # 2. Conflicting processes (prevent OOM and GPU/CPU benchmark contention)
    $blockNames = @('victory-pluh-runtime', 'game_scarlett_master', 'ghidraRun')
    if ($RunMode -eq 'timing') {
        $blockNames += @('cargo', 'rustc', 'lld-link', 'link')
    }
    $running = @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        ($blockNames -contains $_.ProcessName) -or
        ($_.ProcessName -in @('java', 'javaw') -and $_.WorkingSet64 -gt 512MB)
    })
    if ($running.Count -gt 0) {
        $desc = ($running | ForEach-Object { "$($_.ProcessName)(pid=$($_.Id), ws=$([math]::Round($_.WorkingSet64/1MB))MB)" }) -join ', '
        throw "Pre-flight FAILED: conflicting process(es) active: $desc"
    }

    # 3. Free commit memory (game commits ~26+ GB; prevent OOM black screens)
    $os = Get-CimInstance -ClassName Win32_OperatingSystem
    $freeCommitGb = [math]::Round(($os.FreeVirtualMemory * 1KB) / 1GB, 2)
    if ($freeCommitGb -lt $MinFreeCommitGbVal) {
        throw "Pre-flight FAILED: only $freeCommitGb GB free commit memory (minimum required: $MinFreeCommitGbVal GB)."
    }

    # 4. Competing CPU & paging check for timing runs
    if ($RunMode -eq 'timing') {
        $samples = Get-Counter -Counter '\Processor(_Total)\% Processor Time', '\Memory\Pages Input/sec' -SampleInterval 1 -MaxSamples 2 -ErrorAction SilentlyContinue
        if ($samples) {
            $cpuVals = @($samples | ForEach-Object { ($_.CounterSamples | Where-Object { $_.Path -like '*% processor time*' }).CookedValue })
            $pageVals = @($samples | ForEach-Object { ($_.CounterSamples | Where-Object { $_.Path -like '*pages input/sec*' }).CookedValue })
            $avgCpu = ($cpuVals | Measure-Object -Average).Average
            $avgPages = ($pageVals | Measure-Object -Average).Average
            if ($avgCpu -gt $MaxCpuPct) {
                throw ("Pre-flight FAILED: competing CPU is {0:N1}% (max allowed for timing: {1:N1}%)." -f $avgCpu, $MaxCpuPct)
            }
            if ($avgPages -gt $MaxPagesSec) {
                throw ("Pre-flight FAILED: system paging is {0:N0} Pages Input/sec (max allowed for timing: {1:N0})." -f $avgPages, $MaxPagesSec)
            }
            Write-Host ("Pre-flight OK: C:={0} GB free, Commit={1} GB free, CPU={2:N1}%, PagesIn={3:N0}/s" -f $freeGb, $freeCommitGb, $avgCpu, $avgPages)
        }
    } else {
        Write-Host ("Pre-flight OK: C:={0} GB free, Commit={1} GB free (visual mode)" -f $freeGb, $freeCommitGb)
    }
}

# Resolve runtime binary
if (-not $RuntimeExe) {
    $candidates = @(
        (Join-Path $repoRoot 'target\dev-iter\victory-pluh-runtime.exe'),
        (Join-Path $repoRoot 'target\diag\victory-pluh-runtime.exe'),
        (Join-Path $repoRoot 'target\release\victory-pluh-runtime.exe')
    )
    $RuntimeExe = $candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    if (-not $RuntimeExe) {
        $RuntimeExe = Join-Path $repoRoot 'target\diag\victory-pluh-runtime.exe'
    }
}

# Assemble and validate overrides
$overrides = Load-SetFile -Path $SetFile
if ($null -ne $Set) {
    if ($Set -is [System.Collections.IDictionary]) {
        foreach ($k in $Set.Keys) {
            $norm = Normalize-SwitchKey ([string]$k)
            $overrides[$norm] = [string]$Set[$k]
        }
    } else {
        $items = if ($Set -is [System.Array]) { $Set } else { @([string]$Set) }
        foreach ($raw in $items) {
            $entry = [string]$raw
            if ([string]::IsNullOrWhiteSpace($entry)) { continue }
            if ($entry -eq 'System.Collections.Hashtable') {
                throw "PowerShell -File mangled a hashtable into 'System.Collections.Hashtable'. Pass -Set 'VICTORY_KEY=VALUE', invoke with '& scripts\Test-Victory.ps1', or use -SetFile <json>."
            }
            $idx = $entry.IndexOf('=')
            if ($idx -lt 1) {
                throw "Invalid -Set entry '$entry': expected KEY=VALUE."
            }
            $norm = Normalize-SwitchKey $entry.Substring(0, $idx)
            $overrides[$norm] = $entry.Substring($idx + 1).Trim()
        }
    }
}

$drops = @()
foreach ($d in $Drop) {
    if ([string]::IsNullOrWhiteSpace($d)) { continue }
    $drops += (Normalize-SwitchKey $d)
}

# Validate known bad empty values
if ($overrides.Contains('VICTORY_DLSS_PRESET') -and [string]::IsNullOrWhiteSpace($overrides['VICTORY_DLSS_PRESET'])) {
    throw "VICTORY_DLSS_PRESET cannot be empty (use 'default' or drop it)."
}

# Enforce mode hygiene: timing runs never enable heavy PNG/target captures or SUBMIT_SPLIT
$overrides['VICTORY_FRAME_LOG_PICTURE'] = '1'
$overrides['VICTORY_SHUTDOWN_SECONDS'] = [string]$ShutdownSeconds
$overrides['VICTORY_WARMUP_RESTART'] = '0'

$runtimeHome = if ($env:VICTORY_HOME) { $env:VICTORY_HOME } else { Join-Path $env:LOCALAPPDATA 'victory' }
$scratchRoot = Join-Path $runtimeHome 'test-runs'
$stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMdd-HHmmss')
$safeLabel = ($Label -replace '[^A-Za-z0-9._-]', '-')
$runDir = if ($OutDir) { $OutDir } else { Join-Path $scratchRoot "$stamp-$safeLabel" }

if ($Mode -eq 'timing') {
    $overrides['VICTORY_CAPTURE_FRAMES'] = '0'
    $overrides['VICTORY_DUMP_TARGETS'] = '0'
    if ($overrides.Contains('VICTORY_SUBMIT_SPLIT') -and $overrides['VICTORY_SUBMIT_SPLIT'] -eq '1' -and -not $AllowRejected) {
        throw "VICTORY_SUBMIT_SPLIT=1 is blocked in timing mode (+2.1ms profiler overhead). Pass -AllowRejected to force."
    }
} else {
    $captureDir = Join-Path $runDir 'captures'
    if (-not $overrides.Contains('VICTORY_CAPTURE_DIR')) {
        $overrides['VICTORY_CAPTURE_DIR'] = $captureDir
    }
}

if ($NonIntrusive) {
    $overrides['VICTORY_HIDDEN_WINDOW'] = '1'
    $overrides['VICTORY_BLOCK_PHYSICAL_INPUT'] = '1'
}
if ($VirtualMenuKeys) {
    $overrides['VICTORY_MENU_VIRTUAL_KEYS'] = '1'
}
if ($KeysFile) {
    $overrides['VICTORY_KEYS_FILE'] = $KeysFile
}

# Check rejected experiments ledger
Test-RejectedSwitches -EffectiveOverrides $overrides -LedgerPath $rejectedPath -Allow ([bool]$AllowRejected)

# Build runtime arguments
$argsList = @(
    'play', $GameExe,
    '--ignore-saved-settings',
    '--res', '4k',
    '--dlss', $Dlss.ToLowerInvariant(),
    '--fg-type', 'dlss',
    '--fps', "$Fps"
)
if ($Console -eq 'series-s') {
    $argsList += '--series-s'
}
if ($FrameGen -gt 0) {
    $argsList += @('--framegen', "$FrameGen")
}
if ($Rtx5080) {
    $argsList += '--rtx5080'
}
foreach ($d in $drops) {
    $argsList += @('--drop', $d)
}

if ($DryRun) {
    Write-Host "=== Test-Victory.ps1 DRY RUN ==="
    Write-Host "Runtime:   $RuntimeExe"
    Write-Host "GameExe:   $GameExe"
    Write-Host "Mode:      $Mode (Console=$Console, NonIntrusive=$NonIntrusive)"
    Write-Host "RunDir:    $runDir"
    Write-Host "Drops:     $($drops -join ', ')"
    Write-Host "Overrides:"
    foreach ($k in ($overrides.Keys | Sort-Object)) {
        Write-Host "  $k=$($overrides[$k])"
    }
    if (Test-Path -LiteralPath $RuntimeExe -PathType Leaf) {
        $tmpFile = Join-Path ([System.IO.Path]::GetTempPath()) "victory-dryrun-$PID.json"
        try {
            ($overrides | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath $tmpFile -Encoding UTF8
            $probeArgs = @($argsList) + @('--set-file', $tmpFile, '--print-effective-switches')
            Write-Host "`n--- Effective switches from runtime ---"
            & $RuntimeExe @probeArgs
            if ($LASTEXITCODE -ne 0) {
                throw "Runtime --print-effective-switches exited with code $LASTEXITCODE"
            }
        } finally {
            Remove-Item -LiteralPath $tmpFile -Force -ErrorAction SilentlyContinue
        }
    }
    return
}

if (-not (Test-Path -LiteralPath $RuntimeExe -PathType Leaf)) {
    throw "Runtime executable not found: $RuntimeExe"
}
if (-not (Test-Path -LiteralPath $GameExe -PathType Leaf)) {
    throw "Title executable not found: $GameExe"
}

# Acquire machine-wide OS Mutex
$mutexName = 'Global\VictoryPluhBenchLock'
try {
    $mutex = New-Object System.Threading.Mutex($false, $mutexName)
} catch {
    $mutexName = 'Local\VictoryPluhBenchLock'
    $mutex = New-Object System.Threading.Mutex($false, $mutexName)
}

$acquired = $false
try {
    try {
        $acquired = $mutex.WaitOne([TimeSpan]::FromSeconds($WaitLockSeconds))
    } catch [System.Threading.AbandonedMutexException] {
        $acquired = $true
    }
    if (-not $acquired) {
        $lockFile = Join-Path $runtimeHome 'bench.lock.json'
        $holder = if (Test-Path -LiteralPath $lockFile) { Get-Content -LiteralPath $lockFile -Raw } else { 'unknown' }
        throw "Another VIctory-Pluh benchmark/test holds $mutexName. Holder: $holder"
    }

    New-Item -ItemType Directory -Path $runtimeHome -Force | Out-Null
    $lockFile = Join-Path $runtimeHome 'bench.lock.json'
    @{
        pid        = $PID
        label      = $Label
        mode       = $Mode
        startedUtc = (Get-Date).ToUniversalTime().ToString('o')
    } | ConvertTo-Json | Set-Content -LiteralPath $lockFile -Encoding UTF8

    Prune-ScratchCaptures -RootDir $scratchRoot -MaxGb $MaxCaptureGb
    if (-not $SkipResourceGuards) {
        Assert-HostResources -RunMode $Mode -MinDiskGbVal $MinDiskGb -MinFreeCommitGbVal $MinFreeCommitGb -MaxCpuPct $MaxCompetingCpuPct -MaxPagesSec $MaxPagesInPerSec
    }

    New-Item -ItemType Directory -Path $runDir -Force | Out-Null
    $setFilePath = Join-Path $runDir 'overrides.json'
    ($overrides | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath $setFilePath -Encoding UTF8
    $finalArgs = @($argsList) + @('--set-file', $setFilePath)

    # Pre-launch effective switch verification (<1s)
    $effectiveRaw = & $RuntimeExe @($finalArgs + '--print-effective-switches') 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Pre-launch switch validation failed (exit $LASTEXITCODE):`n$($effectiveRaw -join "`n")"
    }
    $effectiveJsonLine = ($effectiveRaw | Where-Object { $_ -match '^\{' } | Select-Object -Last 1)
    if (-not $effectiveJsonLine) {
        throw "Runtime --print-effective-switches produced no JSON output."
    }
    $effectiveMap = $effectiveJsonLine | ConvertFrom-Json
    foreach ($k in $overrides.Keys) {
        $actual = $effectiveMap.$k
        if ([string]$actual -ne [string]$overrides[$k]) {
            throw "Switch verification FAILED pre-launch: expected $k=$($overrides[$k]), got '$actual'."
        }
    }
    foreach ($d in $drops) {
        if ($null -ne $effectiveMap.PSObject.Properties[$d]) {
            throw "Drop verification FAILED pre-launch: $d is still present with value '$($effectiveMap.$d)'."
        }
    }
    $effectiveJsonLine | Set-Content -LiteralPath (Join-Path $runDir 'effective-switches.json') -Encoding UTF8

    # Launch runtime and verify live log line-1 echo within 15 seconds
    $stdoutPath = Join-Path $runDir 'stdout.txt'
    $stderrPath = Join-Path $runDir 'stderr.txt'
    $prevSl = $env:VICTORY_STREAMLINE_DIR
    if ($StreamlineDir) { $env:VICTORY_STREAMLINE_DIR = $StreamlineDir }

    $proc = $null
    try {
        $proc = Start-Process -FilePath $RuntimeExe -ArgumentList $finalArgs `
            -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath `
            -PassThru
        Write-Host "Started $RuntimeExe (pid=$($proc.Id)), watching for live switch echo..."

        $logPath = $null
        $verifiedLive = $false
        $deadline = (Get-Date).AddSeconds(15)
        while ((Get-Date) -lt $deadline) {
            if (Test-Path -LiteralPath $stdoutPath) {
                $outText = Get-Content -LiteralPath $stdoutPath -Raw -ErrorAction SilentlyContinue
                if ($outText -match 'Log:\s*(.+\.log)') {
                    $logPath = $Matches[1].Trim()
                    if (Test-Path -LiteralPath $logPath) {
                        $firstLines = Get-Content -LiteralPath $logPath -TotalCount 5 -ErrorAction SilentlyContinue
                        $jsonEcho = $firstLines | Where-Object { $_ -match '^# EFFECTIVE_SWITCHES_JSON=(.+)$' } | Select-Object -First 1
                        if ($jsonEcho -and $jsonEcho -match '^# EFFECTIVE_SWITCHES_JSON=(.+)$') {
                            $liveMap = $Matches[1] | ConvertFrom-Json
                            foreach ($k in $overrides.Keys) {
                                if ([string]$liveMap.$k -ne [string]$overrides[$k]) {
                                    throw "LIVE log switch mismatch: expected $k=$($overrides[$k]), log echoed '$($liveMap.$k)'."
                                }
                            }
                            foreach ($d in $drops) {
                                if ($null -ne $liveMap.PSObject.Properties[$d]) {
                                    throw "LIVE log drop mismatch: $d still present as '$($liveMap.$d)'."
                                }
                            }
                            $verifiedLive = $true
                            Write-Host "Verified live switch echo in $logPath"
                            break
                        }
                    }
                }
            }
            if ($proc.HasExited) { break }
            Start-Sleep -Milliseconds 250
        }
        if (-not $verifiedLive) {
            if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
            throw "Failed to verify EFFECTIVE_SWITCHES_JSON in runtime log within 15s (logPath='$logPath'). Aborted."
        }

        # Wait for clean shutdown (with hard watchdog +45s margin)
        $hardWaitMs = ($ShutdownSeconds + 45) * 1000
        if (-not $proc.WaitForExit($hardWaitMs)) {
            Write-Warning "Watchdog timeout after $($ShutdownSeconds + 45)s; terminating pid $($proc.Id)."
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            $proc.WaitForExit(5000) | Out-Null
        }

        # Summarize log results & scene fingerprint
        $logContent = if ($logPath -and (Test-Path -LiteralPath $logPath)) { Get-Content -LiteralPath $logPath -Raw -ErrorAction SilentlyContinue } else { '' }
        $deviceErrors = @([regex]::Matches($logContent, '0x887A000[567]|DXGI_ERROR_DEVICE_\w+') | ForEach-Object { $_.Value } | Select-Object -Unique)
        $drawMatches = [regex]::Matches($logContent, 'draws=(\d+)')
        $maxDraws = 0
        foreach ($m in $drawMatches) {
            $n = [int]$m.Groups[1].Value
            if ($n -gt $maxDraws) { $maxDraws = $n }
        }
        $sceneReached = ($MinExpectedDraws -le 0) -or ($maxDraws -ge $MinExpectedDraws)

        $summary = [ordered]@{
            label             = $Label
            mode              = $Mode
            console           = $Console
            exitCode          = $proc.ExitCode
            logPath           = $logPath
            liveSwitchVerified = $verifiedLive
            maxObservedDraws  = $maxDraws
            minExpectedDraws  = $MinExpectedDraws
            sceneReached      = $sceneReached
            deviceErrors      = $deviceErrors
            finishedUtc       = (Get-Date).ToUniversalTime().ToString('o')
        }
        $summaryPath = Join-Path $runDir 'result.json'
        $summary | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $summaryPath -Encoding UTF8
        Write-Host "Run complete -> $summaryPath"
        if (-not $sceneReached) {
            throw "Scene fingerprint FAILED: max observed draws ($maxDraws) < MinExpectedDraws ($MinExpectedDraws). Run likely stayed in menu/wrong room."
        }
    } finally {
        if ($proc -and -not $proc.HasExited) {
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        }
        if ($StreamlineDir) { $env:VICTORY_STREAMLINE_DIR = $prevSl }
        Prune-ScratchCaptures -RootDir $scratchRoot -MaxGb $MaxCaptureGb
    }
} finally {
    if ($acquired) {
        Remove-Item -LiteralPath (Join-Path $runtimeHome 'bench.lock.json') -Force -ErrorAction SilentlyContinue
        $mutex.ReleaseMutex()
    }
    $mutex.Dispose()
}
