#Requires -Version 5.1
#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Installs anpr.exe as an always-on Windows service (auto start, auto restart,
    least-privilege account, firewall rule). Idempotent: re-run to upgrade.

.DESCRIPTION
    Approach (built into Windows, no third-party tools):
      * anpr.exe is a console program, so a small service host (AnprService.cs)
        is compiled with the C# compiler that ships with .NET Framework 4.x and
        registered with the Service Control Manager. It supervises anpr.exe:
        restarts it on any exit (backoff 1-60 s), kills the whole process tree
        (ffmpeg) with a Job Object, stops it gracefully with Ctrl+C, and writes
        rotating logs to <DataRoot>\logs.
      * The service starts automatically (delayed start, after networking) and
        the SCM restarts the host itself if it ever crashes (recovery actions).
      * It runs as the virtual account "NT SERVICE\<ServiceName>" by default: no
        password, no admin rights, write access only to <DataRoot>\data and
        <DataRoot>\logs; anpr.toml and anpr.env are read-only for it.
      * Inbound firewall rule for the API port, limited to anpr.exe and, by
        default, to the local subnet on Domain/Private networks.

    Layout:
      <InstallDir>  (C:\Program Files\ANPR)    anpr.exe, DLLs, anpr-service.exe, models\, ffmpeg\
      <DataRoot>    (C:\ProgramData\ANPR)      anpr.toml, anpr.env (API key), data\, logs\

    Existing anpr.toml / anpr.env and data are never overwritten. The previous
    anpr.exe is kept as anpr.exe.prev for rollback.

.PARAMETER SourceDir
    Folder containing anpr.exe and its DLLs (e.g. target\release or an
    extracted release bundle). Default: the bundle root two levels above this
    script, else <bundle>\target\release.
.PARAMETER ModelsDir
    Folder whose *.onnx / *.txt / *.json files are copied to <InstallDir>\models.
.PARAMETER ConfigTemplate
    Initial anpr.toml when <DataRoot>\anpr.toml does not exist yet.
    Default: deploy\anpr.example.toml.
.PARAMETER FfmpegDir
    Folder containing ffmpeg.exe and ffprobe.exe to bundle into
    <InstallDir>\ffmpeg (put on the service's PATH). Needed unless ffmpeg is on
    the MACHINE PATH (a per-user winget install is not visible to services).
.PARAMETER Port
    API port; used for a new config, the firewall rule and the health check.
.PARAMETER Account
    VirtualAccount (default, NT SERVICE\<name>), LocalService or LocalSystem.
    LocalSystem has full control of everything (including the config and the
    API keys); use it only when a device or driver requires it.
.PARAMETER FirewallProfile
    Firewall profiles for the inbound rule (default Domain, Private).
.PARAMETER FirewallRemoteAddress
    Allowed client addresses (default LocalSubnet; e.g. 10.0.0.0/8, Any).
.PARAMETER NoFirewall
    Do not create the firewall rule.
.PARAMETER NoStart
    Install but do not start the service.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File deploy\windows\install-service.ps1 `
        -SourceDir target\release -ModelsDir ..\models -FfmpegDir C:\tools\ffmpeg\bin
#>
[CmdletBinding()]
param(
    [string]$SourceDir,
    [string]$ModelsDir,
    [string]$ConfigTemplate,
    [string]$FfmpegDir,
    [string]$InstallDir = (Join-Path $env:ProgramFiles 'ANPR'),
    [string]$DataRoot = (Join-Path $env:ProgramData 'ANPR'),
    [ValidatePattern('^[A-Za-z0-9_-]{1,64}$')]
    [string]$ServiceName = 'anpr',
    [ValidateRange(1, 65535)]
    [int]$Port = 8090,
    [ValidateSet('VirtualAccount', 'LocalService', 'LocalSystem')]
    [string]$Account = 'VirtualAccount',
    [ValidateSet('Domain', 'Private', 'Public')]
    [string[]]$FirewallProfile = @('Domain', 'Private'),
    [string[]]$FirewallRemoteAddress = @('LocalSubnet'),
    [switch]$NoFirewall,
    [switch]$NoStart,
    [ValidateRange(10, 900)]
    [int]$HealthTimeoutSec = 90
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$BundleRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$DeployDir = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Write-Step([string]$Message) { Write-Host "[anpr-install] $Message" }
function Write-Warn([string]$Message) { Write-Warning "[anpr-install] $Message" }

function Invoke-NativeCapture([string]$FilePath, [string[]]$Arguments) {
    # Runs a native program and returns @{ ExitCode; Output }. Windows PowerShell 5.1
    # turns redirected stderr lines into error records, which would abort the
    # script under ErrorActionPreference=Stop even when the program succeeds, so
    # the exit code alone decides. Arguments must not contain double quotes
    # (5.1 does not escape them for native programs).
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = @(& $FilePath @Arguments 2>&1 | ForEach-Object { "$_" })
        $code = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previous
    }
    return @{ ExitCode = $code; Output = ($output -join [Environment]::NewLine).Trim() }
}

function Invoke-Native([string]$FilePath, [string[]]$Arguments) {
    $result = Invoke-NativeCapture $FilePath $Arguments
    if ($result.ExitCode -ne 0) {
        throw "$FilePath $($Arguments -join ' ') failed (exit $($result.ExitCode)): $($result.Output)"
    }
}

function Get-EnvFileValue([string]$Path, [string]$Key) {
    # Last KEY=VALUE assignment wins, as in the service host.
    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    $value = $null
    foreach ($line in [IO.File]::ReadAllLines($Path)) {
        if ($line -match ('^\s*' + [regex]::Escape($Key) + '\s*=(.*)$')) {
            $value = $Matches[1].Trim().Trim('"').Trim("'")
        }
    }
    return $value
}

function Copy-IfChanged([string]$Source, [string]$Destination) {
    if (Test-Path -LiteralPath $Destination) {
        $a = Get-FileHash -LiteralPath $Source -Algorithm SHA256
        $b = Get-FileHash -LiteralPath $Destination -Algorithm SHA256
        if ($a.Hash -eq $b.Hash) { return $false }
    }
    Copy-Item -LiteralPath $Source -Destination $Destination -Force
    return $true
}

function ConvertTo-TomlString([string]$Value) {
    return '"' + ($Value -replace '\\', '\\' -replace '"', '\"') + '"'
}

function Get-TomlValue([string]$Text, [string]$Section, [string]$Key) {
    $inSection = $false
    foreach ($line in ($Text -split "`r?`n")) {
        if ($line -match '^\s*\[') {
            $inSection = $line -match ('^\s*\[' + [regex]::Escape($Section) + '\]\s*(#.*)?$')
            continue
        }
        if ($inSection -and $line -match ('^\s*' + [regex]::Escape($Key) + '\s*=\s*("?)([^"#]*)\1')) {
            return $Matches[2].Trim()
        }
    }
    return $null
}

function Get-ServicePrincipal([string]$Account, [string]$ServiceName) {
    # icacls principal of the service account; $null for LocalSystem.
    switch ($Account) {
        'VirtualAccount' { return "NT SERVICE\$ServiceName" }
        'LocalService' { return '*S-1-5-19' }
        default { return $null }
    }
}

function Get-ServiceAclPlan([string]$DataRoot, [string]$DataDir, [string]$LogDir, [string]$Account, [string]$ServiceName) {
    # The access the service account needs, and no more: read + traverse on
    # DataRoot (so anpr.toml and anpr.env, which hold the API keys, can be read
    # but not changed) and modify on the data and log folders only. /grant:r
    # replaces earlier grants of the account (earlier versions of this script
    # granted modify on all of DataRoot). LocalSystem gets no entry: SYSTEM already has
    # full control, and /grant:r for it would lower that to the listed rights.
    $principal = Get-ServicePrincipal $Account $ServiceName
    if (-not $principal) { return @() }
    return @(
        [pscustomobject]@{ Path = $DataRoot; Principal = $principal; Rights = '(OI)(CI)RX' },
        [pscustomobject]@{ Path = $DataDir; Principal = $principal; Rights = '(OI)(CI)M' },
        [pscustomobject]@{ Path = $LogDir; Principal = $principal; Rights = '(OI)(CI)M' }
    )
}

function Get-HealthCheckHost([string]$ConfiguredHost) {
    # Wildcard binds are probed on the loopback address of the same family
    # ("[::]" is IPv6-only on Windows); IPv6 literals need brackets in URLs.
    if (-not $ConfiguredHost -or $ConfiguredHost -eq '0.0.0.0') { return '127.0.0.1' }
    if ($ConfiguredHost -in @('::', '[::]')) { return '[::1]' }
    if ($ConfiguredHost -match ':' -and $ConfiguredHost -notmatch '^\[') { return "[$ConfiguredHost]" }
    return $ConfiguredHost
}

function New-RandomHex([int]$Bytes) {
    $buffer = New-Object byte[] $Bytes
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($buffer) } finally { $rng.Dispose() }
    return -join ($buffer | ForEach-Object { $_.ToString('x2') })
}

function Test-InMachinePath([string]$Exe) {
    $machinePath = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    foreach ($dir in ($machinePath -split ';')) {
        if ($dir -and (Test-Path -LiteralPath (Join-Path $dir $Exe))) { return $true }
    }
    return $false
}

# ------------------------------------------------------------------ sources
if (-not $SourceDir) {
    foreach ($candidate in @($BundleRoot, (Join-Path $BundleRoot 'target\release'))) {
        if (Test-Path -LiteralPath (Join-Path $candidate 'anpr.exe')) { $SourceDir = $candidate; break }
    }
}
if (-not $SourceDir) { throw 'anpr.exe not found: pass -SourceDir <folder containing anpr.exe>' }
$SourceDir = (Resolve-Path -LiteralPath $SourceDir).Path
$SourceExe = Join-Path $SourceDir 'anpr.exe'
if (-not (Test-Path -LiteralPath $SourceExe)) { throw "anpr.exe not found in $SourceDir" }

if (-not $ModelsDir -and (Test-Path -LiteralPath (Join-Path $BundleRoot 'models'))) { $ModelsDir = Join-Path $BundleRoot 'models' }
if ($ModelsDir) { $ModelsDir = (Resolve-Path -LiteralPath $ModelsDir).Path }
if (-not $ConfigTemplate) { $ConfigTemplate = Join-Path $DeployDir 'anpr.example.toml' }
if (-not (Test-Path -LiteralPath $ConfigTemplate)) { throw "config template not found: $ConfigTemplate" }
$HostSource = Join-Path $PSScriptRoot 'AnprService.cs'
if (-not (Test-Path -LiteralPath $HostSource)) { throw "service host source not found: $HostSource" }
if ($FfmpegDir) {
    $FfmpegDir = (Resolve-Path -LiteralPath $FfmpegDir).Path
    foreach ($exe in @('ffmpeg.exe', 'ffprobe.exe')) {
        if (-not (Test-Path -LiteralPath (Join-Path $FfmpegDir $exe))) { throw "$exe not found in $FfmpegDir" }
    }
}

$version = Invoke-NativeCapture $SourceExe @('--version')
if ($version.ExitCode -ne 0) {
    throw "anpr.exe --version failed (exit $($version.ExitCode)); missing DLLs next to it? $($version.Output)"
}
Write-Step "source binary: $($version.Output)"

$InstallExe = Join-Path $InstallDir 'anpr.exe'
$HostExe = Join-Path $InstallDir 'anpr-service.exe'
$ModelsTarget = Join-Path $InstallDir 'models'
$FfmpegTarget = Join-Path $InstallDir 'ffmpeg'
$DataDir = Join-Path $DataRoot 'data'
$LogDir = Join-Path $DataRoot 'logs'
$ConfigFile = Join-Path $DataRoot 'anpr.toml'
$EnvFile = Join-Path $DataRoot 'anpr.env'
$ServiceKey = "HKLM:\SYSTEM\CurrentControlSet\Services\$ServiceName"

# ------------------------------------------------------------------ stop
$existing = Get-Service -Name $ServiceName -ErrorAction SilentlyContinue
if ($existing -and $existing.Status -ne 'Stopped') {
    Write-Step "stopping service $ServiceName"
    Stop-Service -Name $ServiceName -Force
    $existing.WaitForStatus('Stopped', [TimeSpan]::FromSeconds(90))
}
$running = @(Get-Process -Name 'anpr' -ErrorAction SilentlyContinue | Where-Object {
        try { $_.Path -eq $InstallExe } catch { $false } })
if ($running.Count -gt 0) {
    throw "anpr.exe from $InstallDir is still running (pid $($running.Id -join ', ')); stop it and re-run"
}

# ------------------------------------------------------------------ files
foreach ($dir in @($InstallDir, $ModelsTarget, $DataRoot, $DataDir, $LogDir)) {
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
}
# Lock the data folder down BEFORE secrets are written into it: only SYSTEM and
# Administrators (SIDs keep this locale-independent); the service account is
# added once the service exists (section "permissions").
Invoke-Native 'icacls.exe' @($DataRoot, '/inheritance:r', '/grant:r', '*S-1-5-18:(OI)(CI)F', '*S-1-5-32-544:(OI)(CI)F', '/Q')

if ((Test-Path -LiteralPath $InstallExe) -and
    ((Get-FileHash -LiteralPath $InstallExe).Hash -ne (Get-FileHash -LiteralPath $SourceExe).Hash)) {
    Copy-Item -LiteralPath $InstallExe -Destination "$InstallExe.prev" -Force
    Write-Step "previous binary kept as $InstallExe.prev"
}
foreach ($file in @(Get-Item -LiteralPath $SourceExe) + @(Get-ChildItem -LiteralPath $SourceDir -Filter '*.dll' -File)) {
    if (Copy-IfChanged $file.FullName (Join-Path $InstallDir $file.Name)) { Write-Step "installed $($file.Name)" }
}

if ($ModelsDir) {
    $models = @(Get-ChildItem -LiteralPath $ModelsDir -File | Where-Object { $_.Extension -in @('.onnx', '.txt', '.json') })
    if ($models.Count -eq 0) { Write-Warn "no *.onnx/*.txt/*.json files in $ModelsDir" }
    foreach ($m in $models) {
        if (Copy-IfChanged $m.FullName (Join-Path $ModelsTarget $m.Name)) { Write-Step "installed model $($m.Name)" }
    }
}
if (@(Get-ChildItem -LiteralPath $ModelsTarget -Filter '*.onnx' -File).Count -eq 0) {
    Write-Warn "no models in $($ModelsTarget): copy the .onnx files referenced by $ConfigFile there"
}

if ($FfmpegDir) {
    if (-not (Test-Path -LiteralPath $FfmpegTarget)) { New-Item -ItemType Directory -Path $FfmpegTarget | Out-Null }
    foreach ($file in Get-ChildItem -LiteralPath $FfmpegDir -File | Where-Object { $_.Extension -in @('.exe', '.dll') }) {
        if (Copy-IfChanged $file.FullName (Join-Path $FfmpegTarget $file.Name)) { Write-Step "installed ffmpeg\$($file.Name)" }
    }
}
$ffmpegBundled = Test-Path -LiteralPath (Join-Path $FfmpegTarget 'ffmpeg.exe')
if (-not $ffmpegBundled -and -not ((Test-InMachinePath 'ffmpeg.exe') -and (Test-InMachinePath 'ffprobe.exe'))) {
    Write-Warn ('ffmpeg/ffprobe not found for the service: re-run with -FfmpegDir <folder with ffmpeg.exe + ffprobe.exe> ' +
        '(a per-user winget/PATH install is not visible to services); cameras will not work until then')
}

foreach ($doc in @('DEPLOYMENT.md', 'API.md', 'CAMERAS.md')) {
    $src = Join-Path $BundleRoot "docs\$doc"
    if (Test-Path -LiteralPath $src) {
        if (-not (Test-Path -LiteralPath (Join-Path $InstallDir 'docs'))) { New-Item -ItemType Directory -Path (Join-Path $InstallDir 'docs') | Out-Null }
        [void](Copy-IfChanged $src (Join-Path $InstallDir "docs\$doc"))
    }
}
[void](Copy-IfChanged (Join-Path $PSScriptRoot 'uninstall-service.ps1') (Join-Path $InstallDir 'uninstall-service.ps1'))

# Service host: compile to a temporary file, then replace.
$tmpHost = Join-Path ([IO.Path]::GetTempPath()) ("anpr-service-" + [Guid]::NewGuid().ToString('N') + '.exe')
try {
    Add-Type -Path $HostSource -ReferencedAssemblies 'System.ServiceProcess' -OutputAssembly $tmpHost -OutputType ConsoleApplication
    if (Copy-IfChanged $tmpHost $HostExe) { Write-Step "installed $HostExe" }
}
finally {
    Remove-Item -LiteralPath $tmpHost -Force -ErrorAction SilentlyContinue
}

# ------------------------------------------------------------------ config + secrets
if (Test-Path -LiteralPath $ConfigFile) {
    Write-Step "keeping existing $ConfigFile"
}
else {
    $text = [IO.File]::ReadAllText($ConfigTemplate)
    $text = [regex]::Replace($text, '(?m)^data_dir = "data"', ('data_dir = ' + (ConvertTo-TomlString $DataDir)).Replace('$', '$$'))
    $text = [regex]::Replace($text, '(?m)^port = \d+', "port = $Port")
    $evaluator = [System.Text.RegularExpressions.MatchEvaluator] {
        param($m) ConvertTo-TomlString (Join-Path $ModelsTarget $m.Groups[1].Value)
    }
    $text = [regex]::Replace($text, '"models/([^"]+)"', $evaluator)
    [IO.File]::WriteAllText($ConfigFile, $text, $Utf8NoBom)
    Write-Step "created $ConfigFile (add cameras there or via the API)"
}
$configText = [IO.File]::ReadAllText($ConfigFile)
$configPort = Get-TomlValue $configText 'server' 'port'
if ($configPort -and $configPort -ne "$Port") {
    Write-Warn "config uses port $configPort; using it instead of -Port $Port for firewall and health check"
    $Port = [int]$configPort
}
$configHost = Get-TomlValue $configText 'server' 'host'

if (Test-Path -LiteralPath $EnvFile) {
    Write-Step "keeping existing $EnvFile"
}
else {
    $envText = @(
        '# Environment for the anpr service (KEY=VALUE per line). Restart the service after changes.',
        '# API keys, comma-separated. Rotation: add the new key, restart, move clients, remove the old key, restart.',
        "ANPR_API_KEYS=$(New-RandomHex 32)",
        '# Log filter (tracing EnvFilter syntax), e.g. info | debug | info,anpr=debug',
        'ANPR_LOG=info',
        '# Plain log lines (no ANSI colour codes) in the log files',
        'NO_COLOR=1',
        '# Config overrides (full list in docs\DEPLOYMENT.md), e.g.',
        '# ANPR_SERVER_PUBLIC_BASE_URL=https://anpr.example.com'
    ) -join "`r`n"
    [IO.File]::WriteAllText($EnvFile, $envText + "`r`n", $Utf8NoBom)
    Write-Step "created $EnvFile with a new random API key"
}
# The env file overrides anpr.toml (as in the service): firewall + health check.
$envPort = Get-EnvFileValue $EnvFile 'ANPR_SERVER_PORT'
if ($envPort -match '^\d+$' -and [int]$envPort -ne $Port) {
    Write-Warn "$EnvFile sets ANPR_SERVER_PORT=$envPort; using it for firewall and health check"
    $Port = [int]$envPort
}
$envHost = Get-EnvFileValue $EnvFile 'ANPR_SERVER_HOST'
if ($envHost) { $configHost = $envHost }

# ------------------------------------------------------------------ service
$binPath = '"{0}" {1}' -f $HostExe, $ServiceName
$displayName = 'ANPR (number plate recognition)'
$description = 'ANPR API, live cameras and events. Host: anpr-service.exe supervising anpr.exe. Logs: ' + $LogDir
if (-not $existing) {
    New-Service -Name $ServiceName -BinaryPathName $binPath -DisplayName $displayName `
        -Description $description -StartupType Automatic | Out-Null
    Write-Step "created service $ServiceName"
}
$cim = Get-CimInstance -ClassName Win32_Service -Filter "Name='$ServiceName'"
$change = Invoke-CimMethod -InputObject $cim -MethodName Change -Arguments @{
    DisplayName = $displayName; PathName = $binPath; StartMode = 'Automatic'
}
if ($change.ReturnValue -ne 0) { throw "Win32_Service.Change failed with code $($change.ReturnValue)" }
Set-Service -Name $ServiceName -Description $description
Set-ItemProperty -LiteralPath $ServiceKey -Name 'DelayedAutostart' -Value 1 -Type DWord

$startName = switch ($Account) {
    'VirtualAccount' { "NT SERVICE\$ServiceName" }
    'LocalService' { 'NT AUTHORITY\LocalService' }
    'LocalSystem' { 'LocalSystem' }
}
$change = Invoke-CimMethod -InputObject $cim -MethodName Change -Arguments @{ StartName = $startName; StartPassword = '' }
if ($change.ReturnValue -ne 0) { throw "setting the service account to $startName failed with code $($change.ReturnValue)" }
Invoke-Native 'sc.exe' @('sidtype', $ServiceName, 'unrestricted')
# Recovery: restart the host 5 s / 15 s / 60 s after a crash; reset the counter daily.
Invoke-Native 'sc.exe' @('failure', $ServiceName, 'reset=', '86400', 'actions=', 'restart/5000/restart/15000/restart/60000')
Invoke-Native 'sc.exe' @('failureflag', $ServiceName, '1')

$paramKey = Join-Path $ServiceKey 'Parameters'
if (-not (Test-Path -LiteralPath $paramKey)) { New-Item -Path $paramKey -Force | Out-Null }
$appParameters = 'serve -c "{0}"' -f $ConfigFile
$extraPath = (@($FfmpegTarget, $InstallDir) -join ';')
$params = @{
    Application = @('String', $InstallExe); AppParameters = @('String', $appParameters)
    AppDirectory = @('String', $DataRoot); LogDirectory = @('String', $LogDir)
    EnvFile = @('String', $EnvFile); ExtraPath = @('String', $extraPath)
    StopTimeoutMs = @('DWord', 20000); MaxLogMB = @('DWord', 20); MaxLogFiles = @('DWord', 10)
}
foreach ($name in $params.Keys) {
    New-ItemProperty -LiteralPath $paramKey -Name $name -PropertyType $params[$name][0] -Value $params[$name][1] -Force | Out-Null
}

if (-not [System.Diagnostics.EventLog]::SourceExists($ServiceName)) {
    New-EventLog -LogName Application -Source $ServiceName
}

# ------------------------------------------------------------------ permissions
# Data: SYSTEM + Administrators full control (set above); the service account
# reads DataRoot (config, env file) and modifies data\ and logs\ only; nobody
# else has access (the env file holds the API keys).
foreach ($entry in @(Get-ServiceAclPlan $DataRoot $DataDir $LogDir $Account $ServiceName)) {
    Invoke-Native 'icacls.exe' @($entry.Path, '/grant:r', "$($entry.Principal):$($entry.Rights)", '/Q')
}
$principal = Get-ServicePrincipal $Account $ServiceName
if ($principal) {
    Invoke-Native 'icacls.exe' @($InstallDir, '/grant', "$($principal):(OI)(CI)RX", '/Q')
}

# ------------------------------------------------------------------ firewall
if (-not $NoFirewall) {
    Get-NetFirewallRule -Group 'ANPR' -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    New-NetFirewallRule -Name "ANPR-API-In-TCP" -DisplayName "ANPR API (TCP $Port)" -Group 'ANPR' `
        -Description 'Inbound HTTP API / dashboard for the ANPR service' -Direction Inbound -Action Allow `
        -Protocol TCP -LocalPort $Port -Program $InstallExe -Profile $FirewallProfile `
        -RemoteAddress $FirewallRemoteAddress | Out-Null
    Write-Step "firewall: TCP $Port allowed for anpr.exe from $($FirewallRemoteAddress -join ', ') on $($FirewallProfile -join ', ') networks"
}

# ------------------------------------------------------------------ start
if ($NoStart) {
    Write-Step "not started (-NoStart). Start with: Start-Service $ServiceName"
}
else {
    Start-Service -Name $ServiceName
    $tlsCert = Get-EnvFileValue $EnvFile 'ANPR_SERVER_TLS_CERT'
    if (-not $tlsCert) { $tlsCert = Get-TomlValue $configText 'server' 'tls_cert' }
    $scheme = 'http'
    if ($tlsCert) {
        # Built-in TLS: the certificate names the public host, not 127.0.0.1, so the
        # probe skips certificate validation (this installer process only).
        $scheme = 'https'
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        [Net.ServicePointManager]::ServerCertificateValidationCallback = { $true }
    }
    $healthHost = Get-HealthCheckHost $configHost
    $url = "$($scheme)://$($healthHost):$Port/v1/health"
    Write-Step "waiting up to $HealthTimeoutSec s for $url"
    $deadline = (Get-Date).AddSeconds($HealthTimeoutSec)
    $healthy = $false
    $response = $null
    while ((Get-Date) -lt $deadline) {
        try {
            $response = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 3
            if ($response.StatusCode -eq 200) { $healthy = $true; break }
        }
        catch {
            $response = $null
        }
        if ((Get-Service -Name $ServiceName).Status -eq 'Stopped') { break }
        Start-Sleep -Seconds 2
    }
    if (-not $healthy) {
        $logFile = Join-Path $LogDir 'anpr.log'
        if (Test-Path -LiteralPath $logFile) { Get-Content -LiteralPath $logFile -Tail 40 | Write-Host }
        throw "service did not become healthy at $url (log: $logFile). Check config with: & '$InstallExe' check -c '$ConfigFile'"
    }
    Write-Step "healthy: $($response.Content)"
}

Write-Host ''
Write-Host 'ANPR installed.'
Write-Host "  service    $ServiceName ($startName), automatic (delayed) start, restarts on failure"
Write-Host "  binaries   $InstallDir"
Write-Host "  config     $ConfigFile"
Write-Host "  secrets    $EnvFile   (API key: Select-String ANPR_API_KEYS '$EnvFile')"
Write-Host "  data       $DataDir"
Write-Host "  logs       $LogDir\anpr.log  (+ Event Viewer > Windows Logs > Application, source '$ServiceName')"
Write-Host "  manage     Get-Service $ServiceName | Restart-Service $ServiceName | Stop-Service $ServiceName"
Write-Host "  uninstall  & '$InstallDir\uninstall-service.ps1'"
