#Requires -Version 5.1
#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Removes the ANPR Windows service installed by install-service.ps1.

.DESCRIPTION
    Stops and deletes the service, removes its firewall rules and event-log
    source, and deletes the program folder. DATA IS KEPT by default
    (database, evidence images, config, API keys in C:\ProgramData\ANPR); pass
    -RemoveData to delete it as well (asks for confirmation unless -Confirm:$false).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File "C:\Program Files\ANPR\uninstall-service.ps1"
.EXAMPLE
    ... -File uninstall-service.ps1 -RemoveData -Confirm:$false
#>
[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = 'High')]
param(
    [ValidatePattern('^[A-Za-z0-9_-]{1,64}$')]
    [string]$ServiceName = 'anpr',
    [string]$InstallDir = (Join-Path $env:ProgramFiles 'ANPR'),
    [string]$DataRoot = (Join-Path $env:ProgramData 'ANPR'),
    [switch]$KeepBinaries,
    [switch]$RemoveData
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Write-Step([string]$Message) { Write-Host "[anpr-uninstall] $Message" }

$service = Get-Service -Name $ServiceName -ErrorAction SilentlyContinue
if ($service) {
    if ($service.Status -ne 'Stopped') {
        Write-Step "stopping $ServiceName"
        Stop-Service -Name $ServiceName -Force
        $service.WaitForStatus('Stopped', [TimeSpan]::FromSeconds(90))
    }
    $output = & sc.exe delete $ServiceName 2>&1
    if ($LASTEXITCODE -ne 0) { throw "sc.exe delete $ServiceName failed (exit $LASTEXITCODE): $($output | Out-String)" }
    $deadline = (Get-Date).AddSeconds(30)
    while ((Get-Service -Name $ServiceName -ErrorAction SilentlyContinue) -and (Get-Date) -lt $deadline) {
        Start-Sleep -Milliseconds 500
    }
    if (Get-Service -Name $ServiceName -ErrorAction SilentlyContinue) {
        Write-Warning "[anpr-uninstall] $ServiceName is marked for deletion; close services.msc / Event Viewer (or reboot) to finish"
    }
    else {
        Write-Step "service $ServiceName deleted"
    }
}
else {
    Write-Step "service $ServiceName not installed"
}

$rules = @(Get-NetFirewallRule -Group 'ANPR' -ErrorAction SilentlyContinue)
if ($rules.Count -gt 0) {
    $rules | Remove-NetFirewallRule
    Write-Step "removed $($rules.Count) firewall rule(s)"
}

try {
    if ([System.Diagnostics.EventLog]::SourceExists($ServiceName)) {
        Remove-EventLog -Source $ServiceName
        Write-Step "removed event-log source $ServiceName"
    }
}
catch {
    Write-Warning "[anpr-uninstall] could not remove the event-log source: $($_.Exception.Message)"
}

if (-not $KeepBinaries -and (Test-Path -LiteralPath $InstallDir)) {
    Set-Location -LiteralPath $env:SystemRoot   # never delete the current directory
    Remove-Item -LiteralPath $InstallDir -Recurse -Force
    Write-Step "removed $InstallDir"
}

if ($RemoveData) {
    if ((Test-Path -LiteralPath $DataRoot) -and
        $PSCmdlet.ShouldProcess($DataRoot, 'Delete ALL ANPR data (database, evidence images, config, API keys)')) {
        Remove-Item -LiteralPath $DataRoot -Recurse -Force
        Write-Step "removed $DataRoot"
    }
}
elseif (Test-Path -LiteralPath $DataRoot) {
    Write-Step "data kept in $DataRoot (delete it with -RemoveData)"
}
