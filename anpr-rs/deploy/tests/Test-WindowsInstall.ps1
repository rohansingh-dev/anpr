#Requires -Version 5.1
<#
.SYNOPSIS
    Tests for deploy\windows. Needs no administrator rights and installs nothing.

.DESCRIPTION
    * install-service.ps1 and uninstall-service.ps1 parse without errors
    * the service host AnprService.cs compiles exactly as the installer compiles it
    * helper functions of install-service.ps1, loaded without running the
      installer: health-check address, service ACL plan, TOML and env-file
      readers (CRLF input)

    powershell -NoProfile -ExecutionPolicy Bypass -File deploy\tests\Test-WindowsInstall.ps1

    Exit code 0 when every check passed, 1 otherwise.
#>
[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$script:Passed = 0
$script:Failed = 0

function Assert-Equal([string]$Name, $Expected, $Actual) {
    if ($Expected -eq $Actual) { $script:Passed++; return }
    $script:Failed++
    Write-Host "FAIL: $Name`n  expected: [$Expected]`n  actual:   [$Actual]"
}

function Assert-True([string]$Name, [bool]$Condition) {
    if ($Condition) { $script:Passed++; return }
    $script:Failed++
    Write-Host "FAIL: $Name"
}

$windowsDir = Join-Path (Split-Path -Parent $PSScriptRoot) 'windows'
$installer = Join-Path $windowsDir 'install-service.ps1'
$uninstaller = Join-Path $windowsDir 'uninstall-service.ps1'
$hostSource = Join-Path $windowsDir 'AnprService.cs'

# ------------------------------------------------------------------ parsing
$asts = @{}
foreach ($path in @($installer, $uninstaller)) {
    $tokens = $null
    $errors = $null
    $asts[$path] = [System.Management.Automation.Language.Parser]::ParseFile($path, [ref]$tokens, [ref]$errors)
    $messages = @($errors | ForEach-Object { "line $($_.Extent.StartLineNumber): $($_.Message)" }) -join '; '
    Assert-Equal "parse errors in $(Split-Path -Leaf $path) ($messages)" 0 @($errors).Count
}

# ------------------------------------------------------------------ helpers under test
$functionAsts = $asts[$installer].FindAll(
    { param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $true)
$wanted = @('Get-ServicePrincipal', 'Get-ServiceAclPlan', 'Get-HealthCheckHost', 'Get-TomlValue', 'Get-EnvFileValue')
foreach ($name in $wanted) {
    $found = @($functionAsts | Where-Object { $_.Name -eq $name })
    Assert-Equal "install-service.ps1 defines $name once" 1 $found.Count
    if ($found.Count -eq 1) {
        # Dot-source only the function definition: the installer itself never runs.
        . ([scriptblock]::Create($found[0].Extent.Text))
    }
}

# ------------------------------------------------------------------ health-check address
$hostCases = [ordered]@{
    ''            = '127.0.0.1'
    '0.0.0.0'     = '127.0.0.1'
    '::'          = '[::1]'      # "[::]" binds IPv6 only on Windows: probe the IPv6 loopback
    '[::]'        = '[::1]'
    'fd00::5'     = '[fd00::5]'
    '[fd00::5]'   = '[fd00::5]'
    '192.168.1.5' = '192.168.1.5'
    'anpr.local'  = 'anpr.local'
}
foreach ($case in $hostCases.GetEnumerator()) {
    Assert-Equal "Get-HealthCheckHost '$($case.Key)'" $case.Value (Get-HealthCheckHost $case.Key)
}
Assert-Equal 'Get-HealthCheckHost $null' '127.0.0.1' (Get-HealthCheckHost $null)

# ------------------------------------------------------------------ ACL plan
$root = 'C:\ProgramData\ANPR'
$data = 'C:\ProgramData\ANPR\data'
$logs = 'C:\ProgramData\ANPR\logs'

$plan = @(Get-ServiceAclPlan $root $data $logs 'VirtualAccount' 'anpr')
Assert-Equal 'virtual account: three grants' 3 $plan.Count
foreach ($entry in $plan) {
    Assert-Equal "virtual account principal on $($entry.Path)" 'NT SERVICE\anpr' $entry.Principal
}
$rootGrants = @($plan | Where-Object { $_.Path -eq $root })
Assert-Equal 'DataRoot: exactly one grant' 1 $rootGrants.Count
Assert-Equal 'DataRoot (anpr.toml, anpr.env): read and execute only' '(OI)(CI)RX' $rootGrants[0].Rights
foreach ($dir in @($data, $logs)) {
    $grant = @($plan | Where-Object { $_.Path -eq $dir })
    Assert-Equal "$dir`: one grant" 1 $grant.Count
    Assert-Equal "$dir`: modify" '(OI)(CI)M' $grant[0].Rights
}
Assert-True 'no write access to DataRoot itself' (-not @($plan | Where-Object { $_.Path -eq $root -and $_.Rights -match '\b(M|F|W)\b' }))

$plan = @(Get-ServiceAclPlan $root $data $logs 'LocalService' 'anpr')
Assert-Equal 'LocalService: three grants' 3 $plan.Count
Assert-Equal 'LocalService principal' '*S-1-5-19' $plan[0].Principal

# /grant:r for SYSTEM would replace its full control with the listed rights.
$plan = @(Get-ServiceAclPlan $root $data $logs 'LocalSystem' 'anpr')
Assert-Equal 'LocalSystem: no grants' 0 $plan.Count
Assert-Equal 'LocalSystem: no principal' $null (Get-ServicePrincipal 'LocalSystem' 'anpr')

# The installer grants modify rights only through the plan.
$installerText = [IO.File]::ReadAllText($installer)
$planText = @($functionAsts | Where-Object { $_.Name -eq 'Get-ServiceAclPlan' })[0].Extent.Text
$modifyInInstaller = ([regex]::Matches($installerText, [regex]::Escape('(OI)(CI)M'))).Count
$modifyInPlan = ([regex]::Matches($planText, [regex]::Escape('(OI)(CI)M'))).Count
Assert-Equal 'modify grants only come from Get-ServiceAclPlan' $modifyInPlan $modifyInInstaller
Assert-True 'installer applies Get-ServiceAclPlan' ($installerText -match 'Get-ServiceAclPlan \$DataRoot \$DataDir \$LogDir \$Account \$ServiceName')

# ------------------------------------------------------------------ readers (CRLF input)
$toml = "# port = 1`r`n[server]  # main`r`nhost = `"0.0.0.0`"   # bind`r`nport = 9000`r`n`r`n[auth]`r`nport = 1`r`n"
Assert-Equal 'Get-TomlValue port (CRLF)' '9000' (Get-TomlValue $toml 'server' 'port')
Assert-Equal 'Get-TomlValue host (CRLF)' '0.0.0.0' (Get-TomlValue $toml 'server' 'host')
Assert-Equal 'Get-TomlValue other section' '1' (Get-TomlValue $toml 'auth' 'port')
Assert-Equal 'Get-TomlValue missing key' $null (Get-TomlValue $toml 'server' 'tls_cert')

$work = Join-Path ([IO.Path]::GetTempPath()) ('anpr-test-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
try {
    $envFile = Join-Path $work 'anpr.env'
    [IO.File]::WriteAllText($envFile, "# ANPR_SERVER_PORT=1`r`nANPR_SERVER_PORT=9000`r`nANPR_LOG=info`r`nANPR_LOG=`"debug`"`r`n")
    Assert-Equal 'Get-EnvFileValue port (CRLF)' '9000' (Get-EnvFileValue $envFile 'ANPR_SERVER_PORT')
    Assert-Equal 'Get-EnvFileValue last assignment wins' 'debug' (Get-EnvFileValue $envFile 'ANPR_LOG')
    Assert-Equal 'Get-EnvFileValue missing key' $null (Get-EnvFileValue $envFile 'ANPR_SERVER_HOST')
    Assert-Equal 'Get-EnvFileValue missing file' $null (Get-EnvFileValue (Join-Path $work 'none.env') 'ANPR_LOG')

    # -------------------------------------------------------------- service host
    # Same call as install-service.ps1 (compiler warnings count as errors there).
    $exe = Join-Path $work 'AnprService.exe'
    $compileError = $null
    try {
        Add-Type -Path $hostSource -ReferencedAssemblies 'System.ServiceProcess' -OutputAssembly $exe -OutputType ConsoleApplication
    }
    catch {
        $compileError = $_.Exception.Message
    }
    Assert-Equal 'AnprService.cs compiles' $null $compileError
    Assert-True 'AnprService.exe written' (Test-Path -LiteralPath $exe)
}
finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "$script:Passed passed, $script:Failed failed"
if ($script:Failed -gt 0) { exit 1 }
exit 0
