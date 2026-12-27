#!/usr/bin/env bash
# ANPR setup for Raspberry Pi 4 / 5 (and other aarch64 boards) on a 64-bit OS.
#
#   sudo ./deploy/raspberry-pi/setup.sh --binary ./anpr --models ./models
#
# 1. checks board, 64-bit userland, RAM; runs `anpr --version` once, which fails
#    right away when this OS's glibc/libstdc++ is too old for the binary
# 2. decides how ONNX Runtime is provided:
#      bundled - default build: ONNX Runtime is linked into the binary (needs a
#                current OS: Raspberry Pi OS Trixie / Debian 13 / Ubuntu 24.04+)
#      dynamic - binary built with `--features load-dynamic`: downloads the
#                official onnxruntime-linux-aarch64-<ver>.tgz (or uses --ort-tgz),
#                verifies its SHA-256, installs it to /opt/anpr/lib and sets
#                ORT_DYLIB_PATH
#    `--ort auto` (default) detects which kind of binary was given.
# 3. runs deploy/linux/install.sh with the Raspberry Pi edge profile
#    (deploy/raspberry-pi/anpr.pi.toml) as the initial config
# 4. reports power/thermal throttling, swap, storage and clock problems
#
# Idempotent: re-run it to upgrade; existing config, secrets and data are kept.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
BUNDLE_ROOT="$(cd -- "$DEPLOY_DIR/.." && pwd)"
readonly SCRIPT_DIR DEPLOY_DIR BUNDLE_ROOT
readonly INSTALLER="$DEPLOY_DIR/linux/install.sh"
# ort 2.0.0-rc.15 is built against ONNX Runtime API 1.31 and refuses older
# libraries when loading dynamically (newer minors load with a warning).
readonly ORT_MIN_VERSION=1.31.0

# SHA-256 of the official onnxruntime-linux-aarch64-<version>.tgz release assets
# (from the GitHub release metadata of microsoft/onnxruntime). Other versions
# need --ort-sha256 (or are installed unverified with a warning).
known_ort_sha256() {
  case "$1" in
    1.31.0) echo c5b8b3cca31f3d643a3b313b8f42e2d0f16a4fcefd02cda343d97bd5306afaab ;;
    1.31.1) echo 5317505e2da99be65f8e2775ba3c2afd6d2961fd78aba1bd8f56159f48820c78 ;;
    1.32.0) echo 81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939 ;;
    *) echo "" ;;
  esac
}

BINARY=""
MODELS_DIR=""
CONFIG_SRC="$SCRIPT_DIR/anpr.pi.toml"
ORT_MODE=auto
ORT_VERSION=1.31.1
ORT_TGZ=""
ORT_SHA256=""
SKIP_BOARD_CHECK=0
PASSTHRU=()
TMP_DIR=""

[[ -f "$DEPLOY_DIR/linux/install-lib.sh" ]] || {
  printf '[anpr-pi] ERROR: %s is missing (copy the whole deploy/ folder)\n' "$DEPLOY_DIR/linux/install-lib.sh" >&2
  exit 1
}
LOG_PREFIX="[anpr-pi]"
# log/warn/die, run_version (shared with deploy/linux/install.sh)
# shellcheck source=../linux/install-lib.sh
. "$DEPLOY_DIR/linux/install-lib.sh"

cleanup() { if [[ -n "$TMP_DIR" && -d "$TMP_DIR" ]]; then rm -rf -- "$TMP_DIR"; fi; }
trap cleanup EXIT
trap 'printf "[anpr-pi] ERROR: command failed (exit %s) at line %s\n" "$?" "$LINENO" >&2' ERR

usage() {
  cat <<EOF
Usage: sudo $0 [options]

  --binary PATH        anpr binary for aarch64 (default: auto-detect in $BUNDLE_ROOT)
  --models DIR         model directory to install (default: <bundle>/models)
  --config PATH        initial config if /etc/anpr/anpr.toml does not exist
                       (default: $SCRIPT_DIR/anpr.pi.toml)
  --ort MODE           auto | bundled | dynamic   (default: auto)
  --ort-version V      ONNX Runtime release for dynamic mode (default: $ORT_VERSION, minimum $ORT_MIN_VERSION;
                       1.31.x matches this build exactly)
  --ort-tgz FILE       use a pre-downloaded onnxruntime-linux-aarch64-V.tgz (offline install)
  --ort-sha256 HEX     expected SHA-256 of the tarball (built in for 1.31.0, 1.31.1, 1.32.0)
  --skip-board-check   allow non-Raspberry-Pi aarch64 boards without warning
  --host ADDR | --port N | --no-start | --no-enable | --skip-ffmpeg
                       passed through to deploy/linux/install.sh
  -h, --help           show this help
EOF
}

need_arg() { [[ $# -ge 2 && -n "$2" ]] || die "option $1 needs a value"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --binary)           need_arg "$@"; BINARY="$2"; shift 2 ;;
    --models)           need_arg "$@"; MODELS_DIR="$2"; shift 2 ;;
    --config)           need_arg "$@"; CONFIG_SRC="$2"; shift 2 ;;
    --ort)              need_arg "$@"; ORT_MODE="$2"; shift 2 ;;
    --ort-version)      need_arg "$@"; ORT_VERSION="$2"; shift 2 ;;
    --ort-tgz)          need_arg "$@"; ORT_TGZ="$2"; shift 2 ;;
    --ort-sha256)       need_arg "$@"; ORT_SHA256="$2"; shift 2 ;;
    --skip-board-check) SKIP_BOARD_CHECK=1; shift ;;
    --host|--port)      need_arg "$@"; PASSTHRU+=("$1" "$2"); shift 2 ;;
    --no-start|--no-enable|--skip-ffmpeg) PASSTHRU+=("$1"); shift ;;
    -h|--help)          usage; exit 0 ;;
    *)                  usage >&2; die "unknown option: $1" ;;
  esac
done

version_ge() { [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" == "$2" ]]; }

# ---------------------------------------------------------------- platform
[[ "$(id -u)" -eq 0 ]] || die "run as root (sudo $0 ...)"
[[ -x "$INSTALLER" ]] || [[ -f "$INSTALLER" ]] || die "installer not found: $INSTALLER"
[[ "$(uname -m)" == "aarch64" ]] || \
  die "this is $(uname -m): a 64-bit (aarch64) kernel + OS is required (Raspberry Pi OS 64-bit / Ubuntu Server arm64)"
if command -v dpkg >/dev/null 2>&1; then
  userland="$(dpkg --print-architecture)"
  [[ "$userland" == "arm64" ]] || \
    die "userland is $userland (32-bit OS with a 64-bit kernel): reinstall with the 64-bit OS image"
fi
[[ "$(getconf LONG_BIT)" == "64" ]] || die "64-bit userland required"

board="unknown aarch64 board"
if [[ -r /proc/device-tree/model ]]; then board="$(tr -d '\0' < /proc/device-tree/model)"; fi
log "board: $board"
case "$board" in
  *"Raspberry Pi 5"*|*"Compute Module 5"*|*"Raspberry Pi 500"*) ;;
  *"Raspberry Pi 4"*|*"Compute Module 4"*|*"Raspberry Pi 400"*)
    log "Pi 4 class: plan for 1-2 cameras at 2-3 fps (Pi 5 roughly doubles that)" ;;
  *"Raspberry Pi"*)
    warn "older Raspberry Pi models are too slow for live ANPR; use a Pi 4 (4 GB+) or Pi 5" ;;
  *)
    [[ "$SKIP_BOARD_CHECK" -eq 1 ]] || warn "not a Raspberry Pi; continuing (use --skip-board-check to silence)" ;;
esac

mem_mb="$(awk '/^MemTotal:/ { printf "%d", $2 / 1024 }' /proc/meminfo)"
log "memory: ${mem_mb} MB"
if [[ "$mem_mb" -lt 3500 ]]; then
  warn "less than 4 GB RAM: limit to 1 camera and the nano/INT8 detector"
fi

glibc="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')"
glibc="${glibc:-0}"
os_name="unknown"
if [[ -r /etc/os-release ]]; then
  # shellcheck disable=SC1091
  os_name="$(. /etc/os-release && printf '%s' "${PRETTY_NAME:-unknown}")"
fi
log "OS: $os_name, glibc $glibc"

# ---------------------------------------------------------------- binary
if [[ -z "$BINARY" ]]; then
  for candidate in \
      "$BUNDLE_ROOT/anpr" \
      "$BUNDLE_ROOT/target/aarch64-unknown-linux-gnu/release/anpr" \
      "$BUNDLE_ROOT/target/release/anpr"; do
    if [[ -f "$candidate" ]]; then BINARY="$candidate"; break; fi
  done
fi
[[ -n "$BINARY" && -f "$BINARY" ]] || die "anpr binary not found; pass --binary PATH (see README.md: how to get the binary)"
BINARY="$(cd -- "$(dirname -- "$BINARY")" && pwd)/$(basename -- "$BINARY")"
if [[ -z "$MODELS_DIR" && -d "$BUNDLE_ROOT/models" ]]; then MODELS_DIR="$BUNDLE_ROOT/models"; fi

# ---------------------------------------------------------------- ONNX Runtime
case "$ORT_MODE" in
  auto)
    # The ORT_DYLIB_PATH string only exists in binaries built with load-dynamic.
    if grep -q -a 'ORT_DYLIB_PATH' -- "$BINARY"; then ORT_MODE=dynamic; else ORT_MODE=bundled; fi
    log "ONNX Runtime mode (auto-detected): $ORT_MODE" ;;
  bundled|dynamic) log "ONNX Runtime mode: $ORT_MODE" ;;
  *) die "--ort must be auto, bundled or dynamic" ;;
esac

# Run the binary once before anything is downloaded or installed: the dynamic
# linker rejects it immediately when this OS's glibc/libstdc++ is older than the
# one it needs. This is the authoritative check (no fixed version number is
# assumed). install.sh repeats it on the copy it installs, which also covers a
# binary that is not executable where it lies (e.g. on a FAT-formatted stick).
if [[ -x "$BINARY" ]]; then
  if ! probe_out="$(run_version "$BINARY")"; then
    if grep -q 'GLIBC' <<<"$probe_out"; then
      if [[ "$ORT_MODE" == "bundled" ]]; then
        die "this binary does not run on this OS (glibc $glibc): $probe_out
It links ONNX Runtime statically, which needs a current OS. Either upgrade to
Raspberry Pi OS Trixie (Debian 13) / Ubuntu 24.04+, or build with
  --features load-dynamic
against this OS's Debian release (README.md, section 4) and re-run this script
(it then installs the official ONNX Runtime library)."
      fi
      die "this binary was built against a newer glibc than this OS has (glibc $glibc): $probe_out
Build it in a Debian release no newer than this OS (README.md, section 4.B:
--build-arg DEBIAN_RELEASE=bookworm for Raspberry Pi OS Bookworm)."
    fi
    die "'$BINARY --version' failed: $probe_out"
  fi
  log "binary runs on this OS: $probe_out"
else
  log "$BINARY is not executable in place; install.sh checks it after copying"
fi

ORT_LIB=""
if [[ "$ORT_MODE" == "dynamic" ]]; then
  [[ "$ORT_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "--ort-version must look like 1.31.0"
  version_ge "$ORT_VERSION" "$ORT_MIN_VERSION" || \
    die "ONNX Runtime $ORT_VERSION is too old for this build (minimum $ORT_MIN_VERSION)"
  TMP_DIR="$(mktemp -d)"
  tgz="$TMP_DIR/onnxruntime.tgz"
  if [[ -n "$ORT_TGZ" ]]; then
    [[ -f "$ORT_TGZ" ]] || die "--ort-tgz file not found: $ORT_TGZ"
    cp -- "$ORT_TGZ" "$tgz"
  else
    if ! command -v curl >/dev/null 2>&1; then
      DEBIAN_FRONTEND=noninteractive apt-get update -q
      DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends curl ca-certificates
    fi
    url="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-aarch64-${ORT_VERSION}.tgz"
    log "downloading $url"
    curl -fL --retry 3 --proto '=https' --tlsv1.2 -o "$tgz" "$url" || die "download failed: $url"
  fi
  actual_sha="$(sha256sum -- "$tgz" | awk '{print $1}')"
  [[ -n "$ORT_SHA256" ]] || ORT_SHA256="$(known_ort_sha256 "$ORT_VERSION")"
  if [[ -n "$ORT_SHA256" ]]; then
    [[ "${actual_sha,,}" == "${ORT_SHA256,,}" ]] || \
      die "SHA-256 mismatch for the ONNX Runtime $ORT_VERSION tarball: got $actual_sha, expected $ORT_SHA256"
    log "ONNX Runtime tarball SHA-256 verified"
  else
    warn "ONNX Runtime $ORT_VERSION tarball not verified; its SHA-256 is $actual_sha - pin it with --ort-sha256"
  fi
  minor="$(cut -d. -f2 <<<"$ORT_VERSION")"
  if [[ "$minor" -gt 31 ]]; then
    warn "ONNX Runtime $ORT_VERSION is newer than the 1.31 API the ort crate was built for; it loads (with a log notice), but 1.31.x is the intended pairing"
  fi
  mkdir -p -- "$TMP_DIR/x"
  tar -xzf "$tgz" -C "$TMP_DIR/x" --no-same-owner
  ORT_LIB="$(find "$TMP_DIR/x" -maxdepth 3 -name "libonnxruntime.so.${ORT_VERSION}" -print -quit)"
  [[ -n "$ORT_LIB" ]] || ORT_LIB="$(find "$TMP_DIR/x" -maxdepth 3 -name 'libonnxruntime.so' -print -quit)"
  [[ -n "$ORT_LIB" ]] || die "libonnxruntime.so not found in the tarball"
  log "ONNX Runtime library: $(basename -- "$ORT_LIB")"
fi

# ---------------------------------------------------------------- install
args=(--binary "$BINARY" --config "$CONFIG_SRC")
if [[ -n "$MODELS_DIR" ]]; then args+=(--models "$MODELS_DIR"); fi
if [[ -n "$ORT_LIB" ]]; then args+=(--ort-lib "$ORT_LIB"); fi
if [[ ${#PASSTHRU[@]} -gt 0 ]]; then args+=("${PASSTHRU[@]}"); fi
log "running $INSTALLER ${args[*]}"
bash "$INSTALLER" "${args[@]}"

# ---------------------------------------------------------------- health report
log "platform checks:"
if command -v vcgencmd >/dev/null 2>&1; then
  throttled="$(vcgencmd get_throttled 2>/dev/null | sed -n 's/^throttled=//p')"
  temp="$(vcgencmd measure_temp 2>/dev/null | sed -n 's/^temp=//p')"
  log "  SoC temperature: ${temp:-unknown}, throttled flags: ${throttled:-unknown}"
  if [[ -n "$throttled" && "$throttled" != "0x0" ]]; then
    warn "under-voltage or thermal throttling has occurred (flags $throttled): use the official PSU
  (Pi 5: 5 V / 5 A, Pi 4: 5 V / 3 A) and active cooling; throttled CPUs miss vehicles"
  fi
elif [[ -r /sys/class/thermal/thermal_zone0/temp ]]; then
  log "  SoC temperature: $(( $(cat /sys/class/thermal/thermal_zone0/temp) / 1000 )) C"
fi

swap_mb="$(free -m | awk '/^Swap:/ {print $2}')"
log "  swap: ${swap_mb:-0} MB"
if [[ "${swap_mb:-0}" -lt 512 ]]; then
  warn "little or no swap: model loading peaks can hit the OOM killer on 2-4 GB boards (see README: swap)"
fi

data_src="$(findmnt -n -o SOURCE --target /var/lib/anpr 2>/dev/null || true)"
log "  /var/lib/anpr is on: ${data_src:-unknown}"
case "$data_src" in
  /dev/mmcblk*) warn "evidence is written to the SD card: use an SSD (USB 3 / NVMe) for 24x7 operation" ;;
esac

ntp="$(timedatectl show -p NTPSynchronized --value 2>/dev/null || true)"
if [[ "$ntp" != "yes" ]]; then
  warn "clock is not NTP-synchronised: event timestamps and webhook signatures depend on it
  (the Pi has no battery-backed clock by default): sudo systemctl enable --now systemd-time-wait-sync"
fi

governor="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true)"
log "  CPU governor: ${governor:-unknown} (ondemand/schedutil are fine with active cooling)"

log "done. Logs: journalctl -u anpr -f   Benchmark: /opt/anpr/bin/anpr bench --image <photo.jpg> --runs 50"
