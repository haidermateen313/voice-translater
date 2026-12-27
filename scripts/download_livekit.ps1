<#
.SYNOPSIS
    Downloads the official Windows livekit-server.exe release into .\bin\.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\download_livekit.ps1
#>
[CmdletBinding()]
param(
    [string]$Version = "",
    [string]$OutDir = "bin"
)

$ErrorActionPreference = "Stop"

# Resolve paths relative to repository root
$RepoRoot = Split-Path -Parent $PSScriptRoot
$TargetDir = Join-Path $RepoRoot $OutDir
if (-not (Test-Path $TargetDir)) {
    New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
}

Write-Host "Fetching LiveKit release metadata from GitHub..." -ForegroundColor Cyan
$Headers = @{ "User-Agent" = "voice-translator-setup" }
if ([string]::IsNullOrWhiteSpace($Version)) {
    $Release = Invoke-RestMethod -Uri "https://api.github.com/repos/livekit/livekit/releases/latest" -Headers $Headers
} else {
    $Tag = if ($Version.StartsWith("v")) { $Version } else { "v$Version" }
    $Release = Invoke-RestMethod -Uri "https://api.github.com/repos/livekit/livekit/releases/tags/$Tag" -Headers $Headers
}

$Asset = $Release.assets | Where-Object { $_.name -match "windows_amd64\.zip$" } | Select-Object -First 1
if (-not $Asset) {
    throw "Could not find windows_amd64.zip asset in release $($Release.tag_name)."
}

$ZipPath = Join-Path $TargetDir $Asset.name
Write-Host "Downloading $($Asset.name) ($($Release.tag_name))..." -ForegroundColor Cyan
Invoke-WebRequest -Uri $Asset.browser_download_url -OutFile $ZipPath -Headers $Headers

Write-Host "Extracting to $TargetDir..." -ForegroundColor Cyan
Expand-Archive -Path $ZipPath -DestinationPath $TargetDir -Force
Remove-Item -Path $ZipPath -Force

$ExePath = Join-Path $TargetDir "livekit-server.exe"
if (-not (Test-Path $ExePath)) {
    throw "Expected livekit-server.exe at $ExePath after extraction, but it was not found."
}

Write-Host ""
Write-Host "SUCCESS: Installed $ExePath ($($Release.tag_name))" -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "  1. Copy livekit.yaml.example -> livekit.yaml and edit keys/node_ip."
Write-Host "  2. Run: .\bin\livekit-server.exe --config livekit.yaml"
Write-Host "  3. Or quick localhost-only dev: .\bin\livekit-server.exe --dev"
