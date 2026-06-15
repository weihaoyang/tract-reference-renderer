param(
  [string]$HostName = "127.0.0.1",
  [int]$Port = 8076,
  [string]$TargetFile = ""
)

$ErrorActionPreference = "Stop"

function Test-PortInUse {
  param([int]$PortNumber)
  try {
    $connection = Get-NetTCPConnection -State Listen -LocalPort $PortNumber -ErrorAction SilentlyContinue
    return $null -ne $connection
  } catch {
    return $false
  }
}

function Get-ExcludedTcpPortRanges {
  try {
    $lines = netsh interface ipv4 show excludedportrange protocol=tcp 2>$null
    if (-not $lines) {
      return @()
    }
    return $lines | Select-String -Pattern '^\s*\d+\s+\d+' | ForEach-Object {
      if ($_.Line -match '^\s*(\d+)\s+(\d+)') {
        [pscustomobject]@{
          Start = [int]$Matches[1]
          End   = [int]$Matches[2]
        }
      }
    }
  } catch {
    return @()
  }
}

function Test-PortExcluded {
  param(
    [int]$PortNumber,
    $Ranges
  )
  foreach ($range in $Ranges) {
    if ($range.Start -le $PortNumber -and $range.End -ge $PortNumber) {
      return $true
    }
  }
  return $false
}

function Resolve-AvailablePort {
  param(
    [int]$RequestedPort,
    [int]$FallbackStart = 18076,
    $ExcludedRanges
  )

  $candidate = $RequestedPort
  if ((Test-PortInUse -PortNumber $candidate) -or (Test-PortExcluded -PortNumber $candidate -Ranges $ExcludedRanges)) {
    $candidate = [Math]::Max($FallbackStart, $RequestedPort + 1)
    while ((Test-PortInUse -PortNumber $candidate) -or (Test-PortExcluded -PortNumber $candidate -Ranges $ExcludedRanges)) {
      $candidate += 1
    }
  }
  return $candidate
}

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$excludedRanges = Get-ExcludedTcpPortRanges
$effectivePort = Resolve-AvailablePort -RequestedPort $Port -ExcludedRanges $excludedRanges
$env:PYTHONPATH = Join-Path $repoRoot "src"
$env:TRACT_RENDERER_HOST = $HostName
$env:TRACT_RENDERER_PORT = [string]$effectivePort

if ([string]::IsNullOrWhiteSpace($TargetFile)) {
  $productRepoRoot = (Resolve-Path (Join-Path $repoRoot "..\\..")).Path
  $TargetFile = Join-Path $productRepoRoot "data\\tmp\\tract-reference-renderer-ws-target.txt"
}

$targetDir = Split-Path -Parent $TargetFile
if (-not (Test-Path $targetDir)) {
  New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
}

$resolvedWsUrl = "ws://$HostName`:$effectivePort"
Set-Content -LiteralPath $TargetFile -Value $resolvedWsUrl -Encoding utf8

if ($effectivePort -ne $Port) {
  Write-Host "Requested port $Port is unavailable (in use or excluded). Using $effectivePort instead."
}
Write-Host "Starting tract-reference-renderer on $resolvedWsUrl"
Write-Host "Target file: $TargetFile"
py -3 -m tract_reference_renderer
