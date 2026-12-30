# Deploying the ANPR service

How to run `anpr` as an always-on production service: installation, network
exposure, HTTPS, API keys, backups, logs, monitoring, upgrades and sizing.

Related documents: `docs/API.md` (integrations), `docs/CAMERAS.md` (camera
URLs and settings), `deploy/raspberry-pi/README.md` (edge devices),
`deploy/anpr.example.toml` (every configuration key).

Contents:

1. [Choose a deployment](#1-choose-a-deployment)
2. [Install](#2-install)
3. [Configuration files and overrides](#3-configuration-files-and-overrides)
4. [Network: bind address and public URL](#4-network-bind-address-and-public-url)
5. [DNS and HTTPS](#5-dns-and-https)
6. [Firewall](#6-firewall)
7. [API keys and other secrets](#7-api-keys-and-other-secrets)
8. [Backups and restore](#8-backups-and-restore)
9. [Logs](#9-logs)
10. [Monitoring and alerts](#10-monitoring-and-alerts)
11. [Upgrade and rollback](#11-upgrade-and-rollback)
12. [Hardware sizing](#12-hardware-sizing)
13. [Security checklist](#13-security-checklist)
14. [Troubleshooting](#14-troubleshooting)

Values marked **TODO(measure)** have not been measured yet; fill them in from
your own hardware before you size a deployment.

---

## 1. Choose a deployment

| Target | Use | Files |
|---|---|---|
| Linux server or mini PC (systemd) | Recommended for production | `deploy/linux/install.sh`, `deploy/linux/anpr.service` |
| Docker / Docker Compose (+ Caddy for HTTPS) | Hosts that already run containers; quick HTTPS setup | `deploy/docker/` |
| Windows 10/11 or Windows Server (service) | Sites standardised on Windows; any DirectX 12 GPU via DirectML (build feature `directml`) | `deploy/windows/install-service.ps1` |
| Raspberry Pi 4/5, other ARM64 boards | Edge units with 1-2 cameras | `deploy/raspberry-pi/` |
| Reverse proxy | HTTPS, domain, rate limits in front of any of the above | `deploy/caddy/Caddyfile`, `deploy/nginx/anpr.conf` |

What the service needs at run time:

* The `anpr` binary and its models (`.onnx` plus the OCR charset `.txt` and
  the verifier `.json` next to the model).
* `ffmpeg` and `ffprobe` for live cameras (the image API works without them).
* **Linux:** a glibc-based distribution. The default build links the
  prebuilt ONNX Runtime that the `ort` crate downloads at build time, which
  comes from a recent toolchain: plan for a current distribution (Debian 13,
  Ubuntu 24.04, Raspberry Pi OS based on Debian 13). The exact minimum has not
  been measured (glibc 2.39 / libstdc++ 13.2 is the working assumption; on a
  built binary `objdump -T anpr | grep -o 'GLIBC_[0-9.]*' | sort -V | tail -1`
  shows the newest glibc version it needs). You do not have to guess:
  `install.sh` and `setup.sh` run the new binary (`anpr --version`) before they
  install it and stop with an explanation, leaving the current installation
  untouched, when the OS is too old. For older systems (Debian 12, Ubuntu
  22.04, Raspberry Pi OS Bookworm) build with `--features load-dynamic` in the
  same Debian/Ubuntu release (or an older one) and install Microsoft's ONNX
  Runtime 1.31 library with `install.sh --ort-lib` (see
  `deploy/raspberry-pi/README.md`, section 3; the same steps work on x86-64
  with `onnxruntime-linux-x64-1.31.1.tgz`, SHA-256
  `c849e36a1ef3e22d4ff217b9d1ce4a3cf5b9467b975610913ae959ad5b16bdc9`, whose
  `libonnxruntime.so.1.31.1` asks for at most `GLIBC_2.28`, `GLIBCXX_3.4.22`
  and `CXXABI_1.3.11` according to its ELF version table).
* **Windows:** the default build runs on the CPU. For GPU inference build
  with `cargo build --release -p anpr-server --features directml` (any
  DirectX 12 GPU, no CUDA installation) and set `[engine] device = "directml"`
  or leave `auto`. Ship every DLL the build places next to `anpr.exe` (for
  example `DirectML.dll`); `install-service.ps1` copies all `*.dll` files from
  `-SourceDir`. The deployment scripts were developed on Windows 11; Windows
  10 and Windows Server have not been tested.
* **GPU on Linux (NVIDIA):** see [GPU inference on Linux](#gpu-inference-on-linux-nvidia)
  below; `anpr check` prints the execution providers compiled into a binary.

### GPU inference on Linux (NVIDIA)

| Build | ONNX Runtime used | The host needs |
|---|---|---|
| `cargo build --release -p anpr-server --features cuda` (or `tensorrt`) | the prebuilt ONNX Runtime 1.31.0 that `ort` downloads; its Linux GPU build exists **for CUDA 13 only** | an NVIDIA driver for CUDA 13 (R580 or newer), the CUDA 13.x runtime libraries and cuDNN 9 for CUDA 13 (plus TensorRT for `tensorrt`) |
| `--features cuda,load-dynamic` | Microsoft's `onnxruntime-linux-x64-gpu_cuda12-1.31.1.tgz` (SHA-256 `57cd51f677eca19a269cdba31b0c16c15d73a8feea41f170aa8b750447ab1f70`), installed with `install.sh --ort-lib <extracted folder>/lib` | the CUDA 12.x runtime libraries and cuDNN 9 for CUDA 12 |

A CUDA 12 host cannot use the first row: the CUDA provider fails to load and,
with `device = "auto"`, inference silently runs on the CPU. Steps:

1. Install the CUDA and cuDNN libraries from NVIDIA's packages so that the
   dynamic linker finds them (`ldconfig -p | grep -E 'libcudart|libcublas|libcudnn'`).
   Libraries under `/home` are invisible to the service (`ProtectHome=yes`).
2. Ship the provider libraries with the binary. A `--features cuda` build
   places `libonnxruntime_providers_shared.so` and
   `libonnxruntime_providers_cuda.so` (and `..._tensorrt.so`) next to `anpr` in
   `target/release/`; `install.sh` copies every `libonnxruntime_providers_*.so`
   next to `--binary` into `/opt/anpr/bin/`. (With `load-dynamic` they are in
   the archive's `lib/` folder, which `--ort-lib` installs to `/opt/anpr/lib/`.)
3. Give the service the GPU device nodes. The unit allows only video and DRM
   devices (`DevicePolicy=closed` plus two `DeviceAllow=` lines), so add a
   drop-in:

   ```bash
   sudo systemctl edit anpr
   #   [Service]
   #   DeviceAllow=
   #   DevicePolicy=auto
   sudo systemctl restart anpr
   ```

   The empty `DeviceAllow=` clears the unit's list; `DevicePolicy=auto` on its
   own changes nothing while `DeviceAllow=` entries exist. The unit also
   blocks kernel-module loading and setuid helpers, so the NVIDIA modules,
   including `nvidia-uvm`, must be loaded and `/dev/nvidiactl`,
   `/dev/nvidia0` and `/dev/nvidia-uvm` must exist before the service starts
   (check with `ls /dev/nvidia*` after a reboot). If `nvidia-uvm` is missing,
   load it at boot (`echo nvidia-uvm | sudo tee /etc/modules-load.d/nvidia-uvm.conf`)
   and create its device nodes with `nvidia-modprobe -u -c=0` from a oneshot
   unit ordered before `anpr.service`.
4. Set `[engine] device = "cuda"` (or `tensorrt`) and check the result in
   `GET /v1/health` (with an admin key): `providers` lists what the binary was built with, and
   `models.detector_provider` / `models.ocr_provider` show what each model
   really uses (`cuda:0`, or `cpu` after a fallback). With an explicit device
   a provider that fails to load is logged as a warning ("requested device
   unavailable; fell back") and the model runs on the CPU; with
   `device = "auto"` the same fallback is only logged at debug level.

ffmpeg hardware decoding with `hwaccel = "cuda"` needs the same device access.
Docker: `deploy/docker/Dockerfile` is the CPU image, `deploy/docker/Dockerfile.gpu` the NVIDIA one
(`docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build`). In the NVIDIA image
set `"hwaccel": "cuda"` on a camera to decode its video on the card too.

## 2. Install

### Linux (systemd)

From a release bundle (or the repository) on the target machine:

```bash
sudo ./deploy/linux/install.sh --binary ./anpr --models ./models
# behind a reverse proxy on the same host:
sudo ./deploy/linux/install.sh --binary ./anpr --models ./models --host 127.0.0.1
```

The installer is idempotent (re-run it to upgrade). It installs ffmpeg with
apt, creates the system user `anpr`, installs `anpr.service` and waits for
`/v1/health`. A new binary is first copied next to the installed one and run
(`anpr --version`); only if that works does it replace the installed binary,
so a binary built for the wrong architecture or a too-old OS never replaces a
working one. Configuration files with Windows (CRLF) line endings are
accepted. Layout:

| Path | Content | Owner / mode |
|---|---|---|
| `/opt/anpr/bin/anpr` | binary (`anpr.prev` = previous version) | root, 0755 |
| `/opt/anpr/bin/libonnxruntime_providers_*.so` | ONNX Runtime execution providers of GPU builds | root, 0644 |
| `/opt/anpr/models/` | models | root, read-only for `anpr` |
| `/opt/anpr/lib/` | `libonnxruntime.so` for `load-dynamic` builds | root |
| `/etc/anpr/anpr.toml` | configuration (created once, never overwritten) | root:anpr 0640 |
| `/etc/anpr/anpr.env` | API keys and environment overrides | root:anpr 0640 |
| `/var/lib/anpr/` | `anpr.db` (+ `-wal`, `-shm`), `evidence/` | anpr:anpr 0750 |

Service control: `sudo systemctl status|restart|stop anpr`. The unit restarts
the service after any exit (5 s delay, no limit) and applies systemd
sandboxing; check it with `systemd-analyze security anpr`. Customise with
`sudo systemctl edit anpr` (drop-in), not by editing the unit.

### Docker Compose (with Caddy)

```bash
cd deploy/docker
cp .env.example .env                 # set ANPR_DOMAIN, ANPR_API_KEYS, ANPR_MODELS_DIR
docker compose up -d --build
docker compose ps                    # anpr becomes "healthy", then Caddy starts
```

The image is multi-stage and multi-arch (amd64, arm64), runs as a non-root
user, keeps data in the `anpr-data` volume (`/data`) and reads models from
`/models` (read-only bind mount). The `anpr` container is not published on the
host; only Caddy (ports 80/443) is.

Build arguments are listed at the top of `deploy/docker/Dockerfile`. The
default image (Debian 13) links ONNX Runtime into the binary. With
`--build-arg DEBIAN_RELEASE=bookworm --build-arg CARGO_FEATURES=load-dynamic`
the build downloads Microsoft's ONNX Runtime release (`ORT_VERSION`, default
1.31.1), checks its SHA-256, puts it into `/opt/anpr/lib/` and sets
`ORT_DYLIB_PATH`; the build fails if the downloaded file does not match. Every
build runs `anpr --version` in the final image, so an image whose binary
cannot run on its base system is never produced.

### Windows service

In an elevated PowerShell (Windows PowerShell 5.1 is enough):

```powershell
powershell -ExecutionPolicy Bypass -File deploy\windows\install-service.ps1 `
    -SourceDir target\release -ModelsDir ..\models -FfmpegDir C:\tools\ffmpeg\bin
```

How it works: `anpr.exe` is a console program, so the installer compiles a
small service host (`deploy/windows/AnprService.cs`, using the C# compiler
included in Windows) and registers it with the Service Control Manager. The
host starts `anpr.exe`, restarts it whenever it exits (1 s to 60 s backoff),
stops it gracefully with Ctrl+C (hard stop after 20 s), keeps `anpr.exe` and
its ffmpeg processes in a Job Object so that none of them outlives the
service, and writes rotating log files. The service starts automatically
(delayed start) and the Service Control Manager restarts the host itself if
it crashes. It runs as the virtual account `NT SERVICE\anpr` (no password,
no administrator rights) and gets an inbound firewall rule for the API port.
The account may change only `data\` and `logs\` under
`C:\ProgramData\ANPR`; it can read, but not change, `anpr.toml` and
`anpr.env` (as on Linux, where both are `root:anpr 0640`). `-Account
LocalSystem` removes that separation (SYSTEM has full control); use it only
when a device driver requires it.

| Path | Content |
|---|---|
| `C:\Program Files\ANPR\` | `anpr.exe`, DLLs, `anpr-service.exe`, `models\`, `ffmpeg\` (`anpr.exe.prev` = previous version) |
| `C:\ProgramData\ANPR\anpr.toml` | configuration (created once) |
| `C:\ProgramData\ANPR\anpr.env` | API keys and environment overrides (full control: SYSTEM and Administrators; read-only: the service account; no access for anyone else) |
| `C:\ProgramData\ANPR\data\` | `anpr.db`, `evidence\` |
| `C:\ProgramData\ANPR\logs\` | `anpr.log`, `anpr.1.log`, ... |

Service control: `Get-Service anpr`, `Restart-Service anpr`. Uninstall with
`& 'C:\Program Files\ANPR\uninstall-service.ps1'` (keeps data unless
`-RemoveData`). ffmpeg must be bundled with `-FfmpegDir` or be on the
**machine** PATH: a per-user installation is not visible to services.

### Raspberry Pi

See `deploy/raspberry-pi/README.md` (`setup.sh` wraps the Linux installer and
adds the ONNX Runtime choice and Pi health checks).

## 3. Configuration files and overrides

* The configuration is read **once at start-up**: restart the service after
  editing it. Cameras and watchlist entries added through the API take effect
  immediately and are stored in the database.
* Validate before restarting. `check` validates the config, loads the models
  and looks for ffmpeg. On Linux run it as the service user with the service's
  environment file (needed for `ORT_DYLIB_PATH` in `load-dynamic` builds; the
  installer prints the same command):

  ```bash
  sudo systemd-run --quiet --pipe --wait --uid=anpr --gid=anpr \
      -p WorkingDirectory=/var/lib/anpr -p EnvironmentFile=/etc/anpr/anpr.env \
      /opt/anpr/bin/anpr check -c /etc/anpr/anpr.toml
  ```

  Windows (elevated): `& 'C:\Program Files\ANPR\anpr.exe' check -c C:\ProgramData\ANPR\anpr.toml`
  (settings from `anpr.env` are not applied in this case).
* Unknown keys are ignored without a warning: copy key names from
  `deploy/anpr.example.toml`.
* Relative model and TLS paths are resolved against the config file's folder;
  `storage.data_dir` against the working directory. The installers write
  absolute paths.

Environment variables (set them in `anpr.env`; they override the file):

| Variable | Overrides |
|---|---|
| `ANPR_SERVER_HOST`, `ANPR_SERVER_PORT` | `[server] host`, `port` |
| `ANPR_SERVER_PUBLIC_BASE_URL` | `[server] public_base_url` |
| `ANPR_SERVER_TLS_CERT`, `ANPR_SERVER_TLS_KEY` | `[server] tls_cert`, `tls_key` |
| `ANPR_SERVER_CORS_ORIGINS` | `[server] cors_origins` (comma-separated) |
| `ANPR_API_KEYS` (alias `ANPR_AUTH_API_KEYS`) | `[auth] api_keys` (comma-separated; replaces the list) |
| `ANPR_AUTH_ENABLED` | `[auth] enabled` (`true`/`false`) |
| `ANPR_ENGINE_DEVICE`, `ANPR_ENGINE_INTRA_THREADS` | `[engine] device`, `intra_threads` |
| `ANPR_MODELS_DETECTOR`, `ANPR_MODELS_OCR`, `ANPR_MODELS_VERIFIER` | `[models] detector`, `ocr`, `verifier` |
| `ANPR_STORAGE_DATA_DIR` | `[storage] data_dir` |
| `ANPR_CONFIG` | config file path (instead of `-c`) |
| `ANPR_LOG` | log filter (`info`, `debug`, `info,anpr_server=debug`) |
| `NO_COLOR=1` | plain log lines without ANSI colours (set by the systemd unit, the container image and the Windows service host) |
| `ORT_DYLIB_PATH` | path of `libonnxruntime.so` / `onnxruntime.dll` for `load-dynamic` builds |

Only the variables listed are read; other keys can only be set in the file.

## 4. Network: bind address and public URL

`[server] host` decides who can connect:

| `host` | When to use |
|---|---|
| `127.0.0.1` | A reverse proxy (Caddy/nginx) runs on the same machine. Nothing else can reach the service directly. **Recommended with HTTPS.** |
| a LAN address, e.g. `192.168.1.10` | Serve one network only (office LAN, not the camera VLAN or a public interface). The address must exist when the service starts, otherwise it fails and the service manager keeps retrying. |
| `0.0.0.0` (default) | All IPv4 interfaces. Only behind a host firewall (section 6) or inside a container. |
| `[::]` | IPv6 (brackets required). On Linux this usually accepts IPv4 too. |

`[server] public_base_url` is the URL clients use, without a trailing slash,
for example `https://anpr.example.com`. Set it whenever the service is
reached through a proxy or a domain: evidence URLs in events, SSE messages and
webhooks are then absolute (`https://anpr.example.com/media/...`). Without it
they are root-relative (`/media/...`), which webhook receivers cannot resolve.
Docker Compose sets it from `ANPR_DOMAIN`.

## 5. DNS and HTTPS

Use HTTPS for anything that leaves a trusted LAN: API keys travel in headers
(or URLs for the browser endpoints).

### Caddy with Let's Encrypt (recommended)

1. Create DNS records: `anpr.example.com` A (and AAAA if you use IPv6) ->
   the public address of the host (or of the router that forwards to it).
2. Allow inbound TCP 80 and 443 (and UDP 443 for HTTP/3) to the host. Port 80
   is needed for the ACME challenge and redirects.
3. Docker Compose: set `ANPR_DOMAIN` in `deploy/docker/.env` and start the
   stack. Bare metal: install Caddy from your distribution or caddyserver.com,
   copy `deploy/caddy/Caddyfile` to `/etc/caddy/Caddyfile`, set the domain
   (edit the default in the site address or set `ANPR_DOMAIN` for the Caddy
   service), set `[server] host = "127.0.0.1"` for `anpr`, then
   `sudo systemctl reload caddy`.
4. Set `public_base_url = "https://anpr.example.com"` and restart `anpr`.
5. Check: `curl -sI https://anpr.example.com/v1/health` shows HTTP/2 200 and
   a `strict-transport-security` header.

Caddy obtains and renews the certificate automatically. In Docker keep the
`caddy-data` volume: it holds the certificates and the ACME account (losing
it means re-issuing, which Let's Encrypt rate-limits). The provided Caddyfile
also sets security headers, limits request bodies to 25 MB, streams SSE/MJPEG
without buffering, blocks `/metrics` from non-private addresses and removes
API keys from its access and error logs (section 9).

### nginx with certbot

`deploy/nginx/anpr.conf` contains the full server configuration: HTTP to
HTTPS redirect, ACME webroot, Mozilla "intermediate" TLS settings, security
headers, `client_max_body_size 25m`, SSE/MJPEG locations with
`proxy_buffering off` and 1 h timeouts, a rate limit for `/v1/detect` and
snapshots (10 requests/s per client IP, burst 20), `/metrics` restricted to
private networks, an access log format without query strings and an error log
at level `crit` (section 9). The comments at the top list the certbot
commands.

### Without a public domain (LAN only)

* Caddy with `tls internal` (Caddy's own CA; install its root certificate on
  the client machines), or
* a certificate from your company CA, either in the proxy or directly in
  `anpr` (`[server] tls_cert` / `tls_key`, PEM files; restart after renewing), or
* a public domain with a DNS-01 challenge (needs a Caddy build with your DNS
  provider's plugin), which works without opening ports to the internet.

## 6. Firewall

Open only what is needed:

| Direction | Port | From / to | Purpose |
|---|---|---|---|
| Inbound | 443/tcp (+ 443/udp, 80/tcp) | clients / internet | HTTPS via Caddy/nginx (80 for ACME + redirect) |
| Inbound | 8090/tcp | LAN clients only, or nothing (proxy on the same host) | Direct API/dashboard access |
| Outbound | 554/tcp (RTSP) | camera network | Camera streams |
| Outbound | 443/tcp | webhook receivers | Webhook delivery |

Linux (ufw):

```bash
sudo ufw default deny incoming
sudo ufw allow OpenSSH
sudo ufw allow 80,443/tcp
sudo ufw allow 443/udp
# direct access from the office LAN only (skip when a local proxy is used):
sudo ufw allow from 192.168.1.0/24 to any port 8090 proto tcp
sudo ufw enable
```

firewalld:

```bash
sudo firewall-cmd --permanent --add-service=http --add-service=https
sudo firewall-cmd --permanent --add-rich-rule='rule family="ipv4" source address="192.168.1.0/24" port port="8090" protocol="tcp" accept'
sudo firewall-cmd --reload
```

Windows: `install-service.ps1` creates the rule "ANPR API (TCP 8090)" for
`anpr.exe`, limited to the local subnet on Domain/Private networks
(parameters `-FirewallRemoteAddress`, `-FirewallProfile`, `-NoFirewall`).
Inspect it with `Get-NetFirewallRule -Group ANPR`.

Docker: ports published with `ports:` bypass ufw/firewalld (Docker programs
iptables directly). The compose file publishes only Caddy; if you publish
`anpr` directly, bind it to one address (`"192.168.1.10:8090:8090"`).

Cameras: keep them on their own VLAN without internet access and allow only
the ANPR host (and the NVR) to reach them (see `docs/CAMERAS.md`).

## 7. API keys and other secrets

**Generate** a key (any of these):

```bash
/opt/anpr/bin/anpr gen-key            # anpr_<48 hex characters>
openssl rand -hex 32
```
```powershell
& 'C:\Program Files\ANPR\anpr.exe' gen-key
```

Use letters, digits, `-` and `_` only, at least 32 characters. The installers
create one random key in `anpr.env` (`ANPR_API_KEYS=...`). If no key is
configured at all, the service generates one into `<data_dir>/api_key.txt`
at first start and logs a warning.

**Store** keys in `anpr.env` (Linux `/etc/anpr/anpr.env`, root:anpr 0640;
Windows `C:\ProgramData\ANPR\anpr.env`, ACL-protected; Docker `.env` next to
the compose file, mode 0600). Do not commit them to version control.

**These are admin keys**: each one can do everything, also see all companies and
delete data. Keep them for yourself, one per person or tool, comma-separated:
`ANPR_API_KEYS=anpr_asha...,anpr_monitoring...`.

**Everybody else gets a company** (dashboard, **Companies**, or `POST /v1/admin/companies`):
a VMS company, your ERP, the access control. Its keys see only its own cameras,
events and pictures, have limits, and can be made, removed or switched off at any
time without a restart. The server keeps only a hash of these keys: a lost key
cannot be shown again, make a new one.

**Rotate** a company's key: make a second key for the company, let it change over
(the dashboard shows when each key was last used), then remove the old one.

**Rotate** an admin key without downtime:

1. Add the new key to the list next to the old one; restart the service
   (`sudo systemctl restart anpr` / `Restart-Service anpr` /
   `docker compose up -d`). Both keys now work.
2. Change the client to the new key and confirm it works.
3. Remove the old key; restart. Requests with the old key now get `401`.

A restart interrupts SSE/MJPEG connections and pauses camera processing for a
few seconds; schedule rotations accordingly. **Revoke** a leaked key the same
way (remove it and restart immediately).

Other secrets:

* **Webhook secrets** (`[[webhooks]] secret`): long random values
  (`openssl rand -hex 32`), one per receiver, HTTPS URLs only. To rotate, let
  the receiver accept the old and the new secret, change the secret in
  `anpr.toml`, restart, then drop the old secret on the receiver (queued
  deliveries are signed with the secret configured at send time; see
  `docs/API.md`, section 12).
* **Camera passwords** are part of the stream URLs: in `anpr.toml` for
  cameras defined there, and in the database for cameras created through the
  API. The API and logs only show them masked, but database backups and the
  config file contain them: protect both. Use view-only camera accounts.

## 8. Backups and restore

What to back up:

| Item | Location (Linux / Windows / Docker) | How |
|---|---|---|
| Database (events, cameras added via API, watchlist, webhook queue) | `/var/lib/anpr/anpr.db` / `C:\ProgramData\ANPR\data\anpr.db` / volume `anpr-data`: `/data/anpr.db` | SQLite online backup (below) |
| Evidence images | `<data_dir>/evidence/` | file copy / rsync; large |
| Configuration and secrets | `/etc/anpr/` / `C:\ProgramData\ANPR\anpr.toml`, `anpr.env` / `deploy/docker/.env`, `anpr.toml` | file copy (contains secrets: encrypt the backup) |
| Models | `/opt/anpr/models/` / `C:\Program Files\ANPR\models\` / your models folder | keep the release bundles you deploy |
| Certificates | Caddy volume `caddy-data`, `/etc/letsencrypt/` | file copy (can be re-issued) |

**The service makes backups of the database itself**: every 24 hours, the newest 7 are
kept (`[storage] backup_every_hours`, `backup_keep`, or the page **Database** of the
dashboard). They are in `<data_dir>/backups/`, on the same disk: that helps after a mistake,
not after a broken disk, so copy them to another machine as well. The same page makes a
backup at any time, downloads one, and restores one: choose **Restore**, then restart the
service. Before it takes the backup, it sets the present database aside in the same folder
(with `before-restore` in its name), so the step can be undone. A restore also brings back companies and
keys that were removed since that backup; look through the page **Companies** afterwards. The settings on the
page **Database** stay as they are now, and for 24 hours the service deletes nothing because of its age, so
that you can look at the result and still undo it.

**Event numbers** (`seq`) only ever go up, because the companies ask for everything after the last number they
have. The service notes the highest one in the file `last-event-number` beside the database. When it finds an
older database there, it goes on well after that number; the gap is normal. Keep this file when you
replace the database by hand.

By hand: the database uses SQLite in WAL mode, so never copy only `anpr.db` while the
service runs. Use SQLite's online backup, which is consistent while the service keeps
writing:

```bash
# Linux (apt install sqlite3). Run sqlite3 as the service user: a root-owned
# anpr.db-wal/-shm left behind by an interrupted root session would stop the service.
sudo install -d -m 0700 -o anpr -g anpr /var/backups/anpr
sudo -u anpr sqlite3 /var/lib/anpr/anpr.db ".backup '/var/backups/anpr/anpr-$(date +%F).db'"
sudo -u anpr sqlite3 "/var/backups/anpr/anpr-$(date +%F).db" "PRAGMA integrity_check;"   # prints: ok
sudo rsync -a /var/lib/anpr/evidence/ backup-host:/srv/backup/anpr/evidence/

# Docker (the image contains sqlite3)
docker compose exec anpr sqlite3 /data/anpr.db ".backup '/data/anpr-backup.db'"
docker compose cp anpr:/data/anpr-backup.db "./anpr-$(date +%F).db"
docker compose exec anpr rm /data/anpr-backup.db
```

Nightly at 02:15 with 14 days kept (`/etc/cron.d/anpr-backup`; `%` must be
escaped in cron):

```cron
15 2 * * * anpr sqlite3 /var/lib/anpr/anpr.db ".backup '/var/backups/anpr/anpr-$(date +\%F).db'" && find /var/backups/anpr -name 'anpr-*.db' -mtime +14 -delete
```

Windows: `sqlite3.exe` is not part of Windows. Either install the SQLite
command-line tools from sqlite.org and use the same `.backup` command, or stop
the service briefly and copy the files:

```powershell
Stop-Service anpr
Copy-Item C:\ProgramData\ANPR\data\anpr.db* D:\Backup\anpr\ -Force    # anpr.db (+ -wal/-shm if present)
Start-Service anpr
robocopy C:\ProgramData\ANPR\data\evidence D:\Backup\anpr\evidence /MIR /R:1 /W:1
```

Copy backups to another machine, and test a restore regularly.

**Restore:**

1. Stop the service.
2. Move the current `anpr.db`, `anpr.db-wal` and `anpr.db-shm` aside. Stale
   `-wal`/`-shm` files must not stay next to a restored database. Leave
   `last-event-number` where it is.
3. Copy the backup to `<data_dir>/anpr.db`; on Linux
   `sudo chown anpr:anpr /var/lib/anpr/anpr.db` (Windows: the folder ACL is
   inherited). Docker (`docker compose stop anpr` first; runs as the image's
   `anpr` user, so file ownership stays correct):
   `docker compose run --rm --no-deps -v "$PWD/anpr-2026-12-22.db:/restore.db:ro" --entrypoint sh anpr -c 'rm -f /data/anpr.db-wal /data/anpr.db-shm && cp /restore.db /data/anpr.db'`
4. Restore `evidence/` if needed (events whose images are missing still load;
   their image URLs return `404`).
5. Start the service and check `GET /v1/events?limit=5`.

Retention (`[storage] retention_days`, `max_evidence_gb`) deletes old events
and images every hour; backups are the only copy of older data. The age counts from
the day a vehicle was seen or stored, whichever is later, so the vehicles of an old recording
stay as long as all others. When the images need more than `max_evidence_gb`, the
oldest ones go, but only those of companies that use more than an equal share (everything
that belongs to no company counts together as yours). Align both
with your data-protection obligations: plate numbers and vehicle images are
personal data (for example under India's Digital Personal Data Protection
Act, 2023).

## 9. Logs

| Platform | Where | Commands |
|---|---|---|
| Linux | journald | `journalctl -u anpr -f`, `journalctl -u anpr --since "1 hour ago"`, `journalctl -u anpr -p warning` |
| Docker | container log (json-file, 5 x 20 MB per container) | `docker compose logs -f anpr`, `docker compose logs --since 1h caddy` |
| Windows | `C:\ProgramData\ANPR\logs\anpr.log` (rotated at 20 MB, 10 files; registry values `MaxLogMB`, `MaxLogFiles` under the service's `Parameters` key) plus service start/stop/crash entries in Event Viewer > Windows Logs > Application (source `anpr`) | `Get-Content C:\ProgramData\ANPR\logs\anpr.log -Tail 50 -Wait` |
| Caddy | stderr (journald or `docker compose logs caddy`), JSON | |
| nginx | `/var/log/nginx/anpr.access.log` (without query strings), `anpr.error.log` (level `crit`) | |

* Level: `ANPR_LOG` in `anpr.env` (`warn`, `info` (default), `debug`,
  `info,anpr_server=debug`); restart to apply.
* JSON lines for log shippers: add `--log-json` to the command line (Linux:
  `sudo systemctl edit anpr`, then
  `[Service]` / `ExecStart=` / `ExecStart=/opt/anpr/bin/anpr serve -c /etc/anpr/anpr.toml --log-json`;
  Windows: append ` --log-json` to the `AppParameters` value under
  `HKLM\SYSTEM\CurrentControlSet\Services\anpr\Parameters`, then
  `Restart-Service anpr`).
* At `info` level every vehicle event is logged with camera, plate and status.
  Plates are personal data: give logs a retention that matches your policy
  (journald: `SystemMaxUse=` / `MaxRetentionSec=` in `journald.conf`), or use
  `ANPR_LOG=warn` if you do not need per-event lines.
* Camera URLs are logged with the password masked; API keys are never logged
  by the service.
* The provided proxy configurations keep API keys (`?api_key=` in browser
  URLs, the `X-API-Key` header) out of every log they write. nginx: the access
  log leaves out query strings, and the error log runs at level `crit`,
  because nginx copies the complete request line into each error entry (for
  example for every SSE/MJPEG connection that breaks while `anpr` restarts);
  failed requests still appear in the access log with status 502/504. Caddy:
  the same filter is applied to the site's access log and to the default
  logger, which receives the error entries. If you lower the nginx error log
  level to debug something, delete the log afterwards. Keys in URLs can still
  end up in browser history or in other proxies on the way: give browser
  users their own keys so that they can be revoked separately.

## 10. Monitoring and alerts

Health endpoints (no API key needed):

* `GET /v1/health`: `200` while the service runs, with version and uptime. With an
  admin key (`X-API-Key` header) also a summary of models, cameras and webhooks.
* `GET /v1/ready`: `200` when the models are loaded, `503` when the configured
  OCR model is not loaded.

Prometheus metrics at `GET /metrics` (API key needed unless
`[auth] metrics_public = true`):

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `anpr_frames_total` | counter | `camera` | Frames received from the camera |
| `anpr_frames_analysed_total` | counter | `camera` | Frames that passed the motion gate and were analysed |
| `anpr_stage_seconds` | histogram | `stage` = `detect`, `verify`, `ocr` | Inference time per stage |
| `anpr_events_total` | counter | `camera`, `plate_status` | Vehicle events by `confirmed` / `unconfirmed` / `none` |
| `anpr_plates_rejected_total` | counter | `reason` | Plate candidates rejected by the false-positive gate |
| `anpr_http_requests_total` | counter | `route`, `status` | HTTP requests |
| `anpr_camera_streaming` | gauge | `camera` | 1 while the camera delivers frames |

The service does not export process metrics (CPU, memory) or webhook queue
counters: use node_exporter (CPU, memory, disk, temperature) and read
`webhooks` from `/v1/health` with an admin key (for example with a small script
or the Prometheus json_exporter).

Scrape configuration (`prometheus.yml`):

```yaml
scrape_configs:
  - job_name: anpr
    scrape_interval: 15s
    scheme: https                     # http for direct LAN access
    metrics_path: /metrics
    authorization:
      type: Bearer
      credentials_file: /etc/prometheus/anpr_api_key   # file containing one API key
    static_configs:
      - targets: ["anpr.example.com"]                  # or 192.168.1.10:8090
        labels:
          site: main-gate
```

The provided Caddy/nginx configurations answer `/metrics` only for private
source addresses; scrape from inside your network or VPN.

Alert rules (`anpr-alerts.yml`; tune thresholds to your hardware and traffic):

```yaml
groups:
  - name: anpr
    rules:
      - alert: AnprDown
        expr: up{job="anpr"} == 0
        for: 2m
        labels: {severity: critical}
        annotations:
          summary: "ANPR service {{ $labels.instance }} is unreachable"

      - alert: AnprCameraNotStreaming
        expr: anpr_camera_streaming == 0
        for: 5m
        labels: {severity: critical}
        annotations:
          summary: "Camera {{ $labels.camera }} on {{ $labels.instance }} has not streamed for 5 minutes"

      - alert: AnprCameraNotAnalysed
        # frames arrive but none is analysed (with the default [stream.motion]
        # keepalive_ms = 2000 at least one frame every 2 s is analysed, so this
        # means analysis fails: see the log)
        # (`unless` also covers a camera whose analysis never succeeded, which has
        # no anpr_frames_analysed_total series at all)
        expr: rate(anpr_frames_total[10m]) > 0 unless on (instance, camera) rate(anpr_frames_analysed_total[10m]) > 0
        for: 10m
        labels: {severity: warning}
        annotations:
          summary: "Camera {{ $labels.camera }} streams but no frames are analysed"

      - alert: AnprSlowDetection
        expr: histogram_quantile(0.95, sum by (instance, le) (rate(anpr_stage_seconds_bucket{stage="detect"}[10m]))) > 0.5
        for: 15m
        labels: {severity: warning}
        annotations:
          summary: "p95 detection time above 500 ms on {{ $labels.instance }} (CPU overloaded or throttled?)"

      - alert: AnprHttpErrors
        expr: sum by (instance) (rate(anpr_http_requests_total{status=~"5.."}[5m])) > 0.05
        for: 10m
        labels: {severity: warning}
        annotations:
          summary: "ANPR returns HTTP 5xx errors on {{ $labels.instance }}"

      - alert: AnprLowConfirmationRate
        # share of vehicle events with a confirmed plate; a sudden drop points to
        # a dirty/misaligned camera, focus or IR problems
        expr: |
          sum by (instance, camera) (increase(anpr_events_total{plate_status="confirmed"}[6h]))
            / sum by (instance, camera) (increase(anpr_events_total[6h])) < 0.5
          and sum by (instance, camera) (increase(anpr_events_total[6h])) > 50
        for: 1h
        labels: {severity: warning}
        annotations:
          summary: "Camera {{ $labels.camera }}: fewer than half of the vehicles get a confirmed plate"

      - alert: AnprDiskFilling            # node_exporter metric
        expr: node_filesystem_avail_bytes{mountpoint="/var/lib/anpr"} / node_filesystem_size_bytes{mountpoint="/var/lib/anpr"} < 0.10
        for: 30m
        labels: {severity: warning}
        annotations:
          summary: "Less than 10 % free on the ANPR data disk of {{ $labels.instance }}"
```

The last rule assumes `/var/lib/anpr` is its own mount point; use the mount
that holds the data directory otherwise. `anpr_camera_streaming` keeps its last
value after a camera is stopped or deleted through the API (until the service
restarts): silence `AnprCameraNotStreaming` for such cameras. Without
Prometheus, an uptime monitor
on `https://anpr.example.com/v1/health` plus a daily check of
`/v1/health` -> `cameras.streaming` (admin key needed) covers the basics.

## 11. Upgrade and rollback

Before every upgrade: read the release notes, back up the database (section 8)
and keep the previous release bundle (binary, DLLs, models).

**Linux:**

```bash
sudo -u anpr sqlite3 /var/lib/anpr/anpr.db ".backup '/var/backups/anpr/pre-upgrade.db'"
sudo ./deploy/linux/install.sh --binary ./anpr --models ./models    # from the NEW bundle
curl -s http://127.0.0.1:8090/v1/health          # "version" shows the new release
```

The installer runs the new binary once before it replaces the old one (a
binary that cannot run on this host is rejected and nothing changes), keeps
the previous binary as `/opt/anpr/bin/anpr.prev`, keeps `anpr.toml`/`anpr.env`
and restarts the service. Rollback:

```bash
sudo systemctl stop anpr
sudo cp /opt/anpr/bin/anpr.prev /opt/anpr/bin/anpr
# only if the new version changed the database: restore pre-upgrade.db (section 8)
sudo systemctl start anpr
```

Models are replaced by name when the new bundle contains them: to roll a model
back, re-run the installer with the previous bundle's `--models`.

**Docker:** pin the image (`ANPR_IMAGE=registry.example.com/anpr:1.1.0` in
`.env`), then `docker compose pull && docker compose up -d` (or `up -d
--build` when building locally). Rollback: set the previous tag and run
`docker compose up -d` again. Back up `/data` first.

**Windows:** re-run `install-service.ps1` with the new `-SourceDir` (and
`-ModelsDir`). It stops the service, keeps `anpr.exe.prev`, keeps
`anpr.toml`/`anpr.env` and starts the service. Rollback: re-run the installer
with the previous bundle as `-SourceDir` (this also restores the matching
DLLs), or for the binary alone:

```powershell
Stop-Service anpr
Copy-Item 'C:\Program Files\ANPR\anpr.exe.prev' 'C:\Program Files\ANPR\anpr.exe' -Force
Start-Service anpr
```

Database schema changes are applied automatically (forward only) when a new
version starts. An older binary refuses to open a database that a newer
version has migrated ("database schema version N is newer than the newest
version this build supports"): when you roll back the binary across a schema
change, restore the pre-upgrade database as well (events recorded since the
upgrade are then lost unless you export them first via `GET /v1/events`).

During the restart (a few seconds, plus model loading), the API is
unavailable, live cameras pause and SSE clients reconnect. Webhook deliveries
are queued in the database and continue after the restart. Deliveries still
queued for a webhook URL that you removed or changed are marked `dead` at
start-up.

## 12. Hardware sizing

The load has three parts: video decoding (follows the cameras' resolution and
frame rate), detection (follows analysed frames per second, reduced by the
motion gate) and OCR (follows the number of vehicles: at most
`[stream.tracker] max_ocr_per_track` reads per vehicle). Measure your own
hardware:

```bash
anpr bench -c /etc/anpr/anpr.toml --image car.jpg --runs 50
# prints detect and OCR p50, total p50 and p95 per image, and images per second
```

Run it while the service is stopped (or on an identical spare machine):
otherwise both compete for the CPU.

Then run the real cameras for a day and watch CPU/GPU load, temperature,
`rate(anpr_frames_analysed_total[5m])` and `anpr_stage_seconds`.

| Class | Example hardware | Cameras (1080p, 6 fps analysed, motion gate on) | Notes |
|---|---|---|---|
| Edge | Raspberry Pi 5, 8 GB, active cooling | **TODO(measure)** (start with 1) | Nano detector 416/480 INT8, 2-4 fps, ROI; see the Pi guide |
| Small site | Mini PC, Intel N100 class, 16 GB, SSD | **TODO(measure)** | CPU inference |
| Medium site | 8-core x86 desktop/server CPU, 32 GB, SSD | **TODO(measure)** | CPU inference; `intra_threads` near the physical core count |
| Large site | Server CPU + NVIDIA GPU (CUDA/TensorRT build) | **TODO(measure)** | GPU features must be compiled in and the device drop-in added (section 1, GPU inference on Linux); ffmpeg `hwaccel = "cuda"` decoding |
| Windows | PC with a DirectX 12 GPU (build with `--features directml`) | **TODO(measure)** | `device = "directml"` |

**Pictures that companies send** (`POST /v1/live`), measured on 2026-12-24 on a laptop with an Intel Core
i7-12650H (10 cores), processor only, models as delivered, 1280x720 pictures of a road with a vehicle in view most of
the time: 20 to 25 pictures per second in all, each answered in about 0.1 s as long as there is room. That is 3 to 4
cameras at 5 pictures per second; with more, the cameras have to leave out pictures. Pictures in which nothing
moves cost very little, so a quiet gate needs much less. `max_parallel` made no difference between 4 and 16: leave it at 0.

Rough rules (to be confirmed by measurement):

* RAM: the models plus about one decoded frame buffer per camera; 4 GB is a
  practical minimum, 8 GB or more for several cameras. Runtime memory with
  the default models: **TODO(measure)**.
* Disk: evidence dominates. With all images enabled an event stores a full
  frame, an annotated copy and two crops; at 1080p and JPEG quality 85 that is
  roughly 0.5-1 MB per event *(estimate)*. Example: 2,000 vehicles/day x
  0.8 MB x 30 days = about 48 GB. Measure after a day with
  `du -sh /var/lib/anpr/evidence` and set `max_evidence_gb` below the free
  space. Use SSDs; SD cards wear out.
* Network: 2-6 Mbps per 1080p H.264 camera stream.

## 13. Security checklist

* [ ] `[auth] enabled = true`; long random API keys, one per integration, kept
      in `anpr.env`; `metrics_public` and `media_public` stay `false`.
* [ ] HTTPS via Caddy/nginx for any access beyond a trusted LAN; `anpr` bound to
      `127.0.0.1` behind a local proxy, or firewalled to known networks.
* [ ] `public_base_url` set to the HTTPS URL.
* [ ] `cors_origins` lists only your web applications' origins (default `*`).
* [ ] `allow_image_url = false` unless clients need it; `allow_private_image_url`
      stays `false`.
* [ ] Cameras on an isolated VLAN, view-only camera users, no default passwords.
* [ ] Webhook receivers use HTTPS and verify signatures.
* [ ] Backups encrypted and tested; retention set to what you are allowed and
      required to keep.
* [ ] OS, ffmpeg and `anpr` updates applied regularly.
* [ ] `/v1/health` is public and shows the version of the service: restrict it at
      the proxy if that matters in your environment.
* [ ] Admin keys stay with the operator. Everybody else gets a company with a key
      of its own (dashboard, Companies), which sees only its own data.
* [ ] Linux: keep the systemd hardening (`systemd-analyze security anpr`;
      relax `DevicePolicy` only on GPU hosts); Windows: keep the virtual
      service account (not `LocalSystem`).
* [ ] Proxy log settings unchanged (no query strings in logs, nginx error log
      at `crit`).

## 14. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Service restarts in a loop | Read the log (section 9), then run `anpr check -c <config>` as the service user. Common: wrong model path, invalid TOML, port in use, `host` address not present on this machine. |
| `version 'GLIBC_2.xx' not found` / `GLIBCXX_3.4.xx` (or `install.sh`: "needs a newer glibc/libstdc++ than this OS provides") | The default Linux build needs a current distribution (Debian 13 / Ubuntu 24.04); use a `load-dynamic` build on older systems (section 1). The installers check this before installing, so the running version is not affected. |
| GPU host but `/v1/health` shows `"detector_provider": "cpu"` | Set `[engine] device = "cuda"` (with `auto` the fallback is only logged at debug level) and read the warning in `journalctl -u anpr`. Common causes: a CUDA 12 host with the bundled CUDA 13 build, `libonnxruntime_providers_*.so` missing next to the binary, cuDNN missing, or no device access (drop-in in section 1). |
| Windows: `anpr.exe --version failed` in the installer, or a missing DLL such as `DirectML.dll` | Copy all DLLs from the build folder next to `anpr.exe` (`-SourceDir` must contain them). |
| `database schema version N is newer than ...` | A newer build migrated the database: run that build, or restore the pre-upgrade backup (section 11). |
| `/v1/ready` returns 503 | The OCR model did not load: see the log at start-up ("models loaded" line or the error). |
| `401 invalid API key` | Key not in `ANPR_API_KEYS`, or the service was not restarted after a change. `?api_key=` works only on GET requests. |
| Image URLs in webhooks are relative | Set `public_base_url`. |
| A company gets `503 busy` | More pictures arrive than this machine can analyse. The dashboard, page **Connections**, shows how many are working and waiting. Fewer pictures per second, fewer cameras, or a faster machine (section 12). One company can have at most half of `max_parallel` + `max_queue` pictures at the same time (40 with 16 and 64): raise `[server] max_queue` for a company with more cameras than that. |
| A company gets `429` | One of its limits (dashboard, **Companies**), or the rate limit in `anpr.conf` for `/v1/detect` (that answer is HTML, not JSON). |
| A company cannot reach the base URL | It must be a public address: `public_base_url`, DNS and the firewall (sections 4 to 6). Test `<base URL>/v1/health` from outside your network. |
| SSE or MJPEG stalls behind a proxy | Proxy buffering or short read timeouts: use the provided Caddy/nginx configurations. |
| Camera stays in `backoff` | See `docs/CAMERAS.md`, section 8 (`ffprobe` the URL from the ANPR host). |
| `ffmpeg not found` in `anpr check` | Linux: `apt install ffmpeg`; Windows: `-FfmpegDir` or ffmpeg on the machine PATH; or set `[stream] ffmpeg_path`. |
| Disk fills up | Lower `[storage] max_evidence_gb` / `retention_days`, or set `[stream] save_annotated` / `save_unconfirmed_evidence` to `false`. |
| Webhook `pending` / `dead` counts grow (`GET /v1/webhooks`) | The receiver fails or is unreachable: look for `webhook` warnings in the log; check its URL, TLS certificate and that it answers `2xx` within `timeout_ms`. |
