@echo off
REM ============================================================
REM  ANPR - one-click launcher (Windows)
REM  Double-click this file to start the ANPR server and open its
REM  dashboard in your browser. This window is the server: press
REM  Ctrl+C in it to stop ANPR. Closing the window also stops it,
REM  but skips the clean shutdown, so the last few seconds of
REM  camera events can be lost.
REM
REM    run_project.bat                start, then open the dashboard
REM    run_project.bat --no-browser   start without opening a browser
REM
REM  The first run writes anpr.toml next to this file (every setting,
REM  commented), with the server reachable from this machine only.
REM  To reach it from other machines by IP, set host = "0.0.0.0" in
REM  anpr.toml and allow the port in the firewall. Sign in to the
REM  dashboard with the key in data\api_key.txt (written on first
REM  start unless anpr.toml sets auth.api_keys). Needs the release
REM  build anpr-rs\target\release\anpr.exe.
REM ============================================================
setlocal EnableExtensions
pushd "%~dp0"
title ANPR server
REM use %CD% from here on: %~dp0 can resolve wrongly after changing folder
set "LAUNCH_EXE=%CD%\anpr-rs\target\release\anpr.exe"
set "LAUNCH_TOML=%CD%\anpr.toml"
set "PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
set "LAUNCH_CURL=%SystemRoot%\System32\curl.exe"
set "NOBROWSER="
if /i "%~1"=="--no-browser" set "NOBROWSER=1"
REM the config is passed with -c; a stray ANPR_CONFIG would break init-config
set "ANPR_CONFIG="

if not exist "%LAUNCH_EXE%" goto nobuild

if exist anpr.toml goto config_ready
"%LAUNCH_EXE%" init-config anpr.toml >nul
if %errorlevel% neq 0 goto noconfig
if not exist anpr.toml goto noconfig
REM first run: listen on this machine only, as the old dashboards did
"%PS%" -NoProfile -NonInteractive -Command "try { $p = $env:LAUNCH_TOML; $t = [IO.File]::ReadAllText($p); $n = $t -replace '(?m)^host = .0\.0\.0\.0.', ('host = ' + [char]34 + '127.0.0.1' + [char]34); if ($n -eq $t) { exit 3 }; [IO.File]::WriteAllText($p, $n); exit 0 } catch { exit 2 }"
if %errorlevel% neq 0 goto localfail
echo Wrote anpr.toml. Edit it to change the port, the models or who can connect.
:config_ready

REM dashboard address: [server] in anpr.toml, then the environment overrides
REM the server itself applies (ANPR_SERVER_HOST / _PORT / _TLS_CERT)
set "HOST="
set "PORT="
set "TLS="
for /f "tokens=2 delims== " %%a in ('findstr /r /b /c:"host *=" anpr.toml') do if not defined HOST set "HOST=%%~a"
for /f "tokens=2 delims== " %%a in ('findstr /r /b /c:"port *=" anpr.toml') do if not defined PORT set "PORT=%%~a"
for /f "tokens=2 delims== " %%a in ('findstr /r /b /c:"tls_cert *=" anpr.toml') do if not defined TLS set "TLS=%%~a"
if defined ANPR_SERVER_HOST set "HOST=%ANPR_SERVER_HOST%"
if defined ANPR_SERVER_PORT set "PORT=%ANPR_SERVER_PORT%"
if defined ANPR_SERVER_TLS_CERT set "TLS=%ANPR_SERVER_TLS_CERT%"
if defined HOST set "HOST=%HOST:'=%"
if defined TLS set "TLS=%TLS:'=%"
if not defined PORT set "PORT=8090"
if not defined HOST set "HOST=127.0.0.1"
if "%HOST%"=="0.0.0.0" set "HOST=127.0.0.1"
if "%HOST%"=="::" set "HOST=[::1]"
if "%HOST%"=="[::]" set "HOST=[::1]"
if not "%HOST:~0,1%"=="[" if not "%HOST::=%"=="%HOST%" set "HOST=[%HOST%]"
set "SCHEME=http"
if defined TLS set "SCHEME=https"
set "LAUNCH_URL=%SCHEME%://%HOST%:%PORT%/"

REM already running? (curl ships with Windows 10 1803 and later; -k: this is a
REM local check, so a self-signed certificate is fine)
if not exist "%LAUNCH_CURL%" goto check_loading
"%LAUNCH_CURL%" -sk --max-time 3 "%LAUNCH_URL%v1/health" 2>nul | findstr /c:"uptime_s" >nul
if %errorlevel% equ 0 goto already
:check_loading
REM still loading models in another window? then start nothing
"%PS%" -NoProfile -NonInteractive -Command "if (Get-CimInstance Win32_Process -Filter 'Name=''anpr.exe''' | Where-Object { $_.ExecutablePath -eq $env:LAUNCH_EXE -and $_.CommandLine -match '\sserve\s*$' }) { exit 4 }; exit 1"
if %errorlevel% equ 4 goto starting

set "MSG=Starting ANPR. The dashboard opens at %LAUNCH_URL% once the models are loaded."
if defined NOBROWSER set "MSG=Starting ANPR. The dashboard will be at %LAUNCH_URL% once the models are loaded."
echo %MSG%
echo Sign in with the API key in data\api_key.txt. Press Ctrl+C to stop ANPR.
echo.
REM open the browser once /v1/health answers; give up when the server has exited
if not defined NOBROWSER start "" /b "%PS%" -NoProfile -NonInteractive -Command "$ProgressPreference = 'SilentlyContinue'; $u = $env:LAUNCH_URL + 'v1/health'; $c = $env:LAUNCH_CURL; for ($i = 0; $i -lt 180; $i++) { if ($i -ge 2 -and -not (Get-Process anpr -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $env:LAUNCH_EXE })) { exit 1 }; try { if (Test-Path -LiteralPath $c) { $t = (& $c -sk --max-time 2 $u) -join '' } else { $t = (Invoke-WebRequest -Uri $u -UseBasicParsing -TimeoutSec 2).Content }; if ($t -match 'uptime_s') { Start-Process $env:LAUNCH_URL; exit 0 } } catch {}; Start-Sleep -Seconds 1 }"
REM keep ONNX Runtime start-up detail out of this window (set ANPR_LOG to override)
if not defined ANPR_LOG set "ANPR_LOG=info,ort=warn"
"%LAUNCH_EXE%" -c anpr.toml serve
set "CODE=%errorlevel%"
echo.
echo ANPR stopped (exit code %CODE%).
pause
exit /b %CODE%

:already
echo ANPR is already running at %LAUNCH_URL%
if not defined NOBROWSER start "" "%LAUNCH_URL%"
ping -n 3 127.0.0.1 >nul
exit /b 0

:starting
echo ANPR is already starting in another window. Its dashboard opens when the models are loaded.
ping -n 4 127.0.0.1 >nul
exit /b 0

:nobuild
echo The ANPR server is not built yet. Build it once (needs Rust):
echo     cd anpr-rs
echo     cargo build --release -p anpr-server
pause
exit /b 1

:noconfig
echo Could not write anpr.toml next to this file.
pause
exit /b 1

:localfail
del anpr.toml 2>nul
echo Could not limit the new anpr.toml to this machine, so it was not kept.
echo Create it yourself and set host in its [server] section:
echo     "%LAUNCH_EXE%" init-config anpr.toml
pause
exit /b 1
