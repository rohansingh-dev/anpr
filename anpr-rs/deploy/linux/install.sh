#!/usr/bin/env bash
# ANPR installer for systemd-based Linux (Debian, Ubuntu, Raspberry Pi OS; other
# distributions work if ffmpeg is installed beforehand).
#
# Idempotent: safe to re-run for upgrades. It never overwrites an existing
# /etc/anpr/anpr.toml or /etc/anpr/anpr.env and never touches /var/lib/anpr data.
#
#   sudo ./deploy/linux/install.sh --binary ./anpr --models ./models
#
# What it does:
#   1. checks the binary (CPU architecture)
#   2. installs ffmpeg/ffprobe with apt when missing
#   3. creates the system user `anpr` (+ groups video/render when present)
#   4. creates /opt/anpr, /etc/anpr, /var/lib/anpr with tight permissions
#   5. installs the binary only after the new file has passed `anpr --version`
#      on this host (the previous one is kept as /opt/anpr/bin/anpr.prev), the
#      ONNX Runtime provider libraries next to it (GPU builds), the models and an
#      optional libonnxruntime.so (load-dynamic builds)
#   6. creates /etc/anpr/anpr.toml and /etc/anpr/anpr.env (with a random API
#      key) on first install only
#   7. installs + enables + (re)starts anpr.service and waits for /v1/health
#
# Helper functions live in install-lib.sh next to this script (tested by
# deploy/tests/test_install_lib.sh).
set -Eeuo pipefail

readonly PREFIX=/opt/anpr
readonly CONF_DIR=/etc/anpr
readonly DATA_DIR=/var/lib/anpr
readonly SERVICE_USER=anpr
readonly UNIT_NAME=anpr.service
readonly UNIT_DEST=/etc/systemd/system/anpr.service

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
BUNDLE_ROOT="$(cd -- "$DEPLOY_DIR/.." && pwd)"
readonly SCRIPT_DIR DEPLOY_DIR BUNDLE_ROOT

if [[ ! -f "$SCRIPT_DIR/install-lib.sh" ]]; then
  printf '[anpr-install] ERROR: %s is missing (copy the whole deploy/ folder)\n' "$SCRIPT_DIR/install-lib.sh" >&2
  exit 1
fi
LOG_PREFIX="[anpr-install]"
# shellcheck source=install-lib.sh
. "$SCRIPT_DIR/install-lib.sh"

BINARY=""
MODELS_DIR=""
CONFIG_SRC=""
ORT_LIB=""
NEW_HOST=""
NEW_PORT=""
SKIP_FFMPEG=0
DO_ENABLE=1
DO_START=1
HEALTH_TIMEOUT=90

on_err() { printf '[anpr-install] ERROR: command failed (exit %s) at line %s\n' "$1" "$2" >&2; }
trap 'on_err $? $LINENO' ERR
trap remove_staged_files EXIT

usage() {
  cat <<EOF
Usage: sudo $0 [options]

Options:
  --binary PATH      anpr executable to install
                     (default: first of <bundle>/anpr, <bundle>/target/release/anpr,
                      <bundle>/target/aarch64-unknown-linux-gnu/release/anpr,
                      <bundle>/target/x86_64-unknown-linux-gnu/release/anpr).
                     ONNX Runtime provider libraries next to it
                     (libonnxruntime_providers_*.so, GPU builds) are installed too.
  --models DIR       directory whose *.onnx / *.txt / *.json files are copied to
                     $PREFIX/models (default: <bundle>/models when it exists)
  --config PATH      initial config, used only when $CONF_DIR/anpr.toml does not
                     exist yet (default: $DEPLOY_DIR/anpr.example.toml)
  --ort-lib PATH     libonnxruntime.so.<version> (or the lib/ folder of an extracted
                     onnxruntime-linux-<arch>-<version>.tgz) for binaries built with
                     the cargo feature load-dynamic; copied to $PREFIX/lib and
                     ORT_DYLIB_PATH is set in $CONF_DIR/anpr.env
  --host ADDR        [server] host for a NEW config (e.g. 127.0.0.1 behind a proxy)
  --port N           [server] port for a NEW config
  --skip-ffmpeg      do not install ffmpeg with apt
  --no-enable        do not enable the service at boot
  --no-start         do not (re)start the service
  --health-timeout S seconds to wait for /v1/health after start (default $HEALTH_TIMEOUT)
  -h, --help         show this help

<bundle> = $BUNDLE_ROOT
EOF
}

need_arg() { [[ $# -ge 2 && -n "$2" ]] || die "option $1 needs a value"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --binary)         need_arg "$@"; BINARY="$2"; shift 2 ;;
    --models)         need_arg "$@"; MODELS_DIR="$2"; shift 2 ;;
    --config)         need_arg "$@"; CONFIG_SRC="$2"; shift 2 ;;
    --ort-lib)        need_arg "$@"; ORT_LIB="$2"; shift 2 ;;
    --host)           need_arg "$@"; NEW_HOST="$2"; shift 2 ;;
    --port)           need_arg "$@"; NEW_PORT="$2"; shift 2 ;;
    --skip-ffmpeg)    SKIP_FFMPEG=1; shift ;;
    --no-enable)      DO_ENABLE=0; shift ;;
    --no-start)       DO_START=0; shift ;;
    --health-timeout) need_arg "$@"; HEALTH_TIMEOUT="$2"; shift 2 ;;
    -h|--help)        usage; exit 0 ;;
    *)                usage >&2; die "unknown option: $1" ;;
  esac
done

# ---------------------------------------------------------------- pre-flight
[[ "$(id -u)" -eq 0 ]] || die "run as root (sudo $0 ...)"
[[ "$(uname -s)" == "Linux" ]] || die "this installer supports Linux only"
command -v systemctl >/dev/null 2>&1 || die "systemd (systemctl) is required"
[[ -d /run/systemd/system ]] || die "systemd is not the running init system"
if [[ -n "$NEW_PORT" ]]; then
  [[ "$NEW_PORT" =~ ^[0-9]+$ ]] && (( 10#$NEW_PORT >= 1 && 10#$NEW_PORT <= 65535 )) || \
    die "--port must be a number between 1 and 65535"
  NEW_PORT="$((10#$NEW_PORT))"
fi
[[ "$HEALTH_TIMEOUT" =~ ^[0-9]+$ ]] || die "--health-timeout must be a number of seconds"
if [[ -n "$NEW_HOST" ]] && ! valid_host "$NEW_HOST"; then
  die "--host must be an IP address or host name (IPv6 in brackets, e.g. [::]): $NEW_HOST"
fi

if [[ -z "$BINARY" ]]; then
  for candidate in \
      "$BUNDLE_ROOT/anpr" \
      "$BUNDLE_ROOT/target/release/anpr" \
      "$BUNDLE_ROOT/target/aarch64-unknown-linux-gnu/release/anpr" \
      "$BUNDLE_ROOT/target/x86_64-unknown-linux-gnu/release/anpr"; do
    if [[ -f "$candidate" ]]; then BINARY="$candidate"; break; fi
  done
fi
[[ -n "$BINARY" ]] || die "no anpr binary found; pass --binary PATH"
[[ -f "$BINARY" ]] || die "binary not found: $BINARY"

if [[ -z "$MODELS_DIR" && -d "$BUNDLE_ROOT/models" ]]; then
  MODELS_DIR="$BUNDLE_ROOT/models"
fi
[[ -z "$MODELS_DIR" || -d "$MODELS_DIR" ]] || die "models directory not found: $MODELS_DIR"

[[ -n "$CONFIG_SRC" ]] || CONFIG_SRC="$DEPLOY_DIR/anpr.example.toml"
[[ -f "$CONFIG_SRC" ]] || die "config template not found: $CONFIG_SRC"
[[ -f "$SCRIPT_DIR/anpr.service" ]] || die "unit file not found: $SCRIPT_DIR/anpr.service"
if [[ -n "$ORT_LIB" && -d "$ORT_LIB" ]]; then
  # A lib/ folder was given: prefer the fully versioned file (libonnxruntime.so.1.31.1).
  ort_candidate=""
  for f in "$ORT_LIB"/libonnxruntime.so.[0-9]*.[0-9]*.[0-9]* "$ORT_LIB"/libonnxruntime.so; do
    if [[ -e "$f" ]]; then ort_candidate="$f"; break; fi
  done
  [[ -n "$ort_candidate" ]] || die "no libonnxruntime.so* in directory $ORT_LIB"
  ORT_LIB="$ort_candidate"
fi
[[ -z "$ORT_LIB" || -f "$ORT_LIB" ]] || die "ONNX Runtime library not found: $ORT_LIB"

bin_arch="$(elf_machine "$BINARY")"
host_arch="$(uname -m)"
[[ "$bin_arch" != "not-elf" ]] || die "$BINARY is not a Linux (ELF) executable"
[[ "$bin_arch" == "$host_arch" ]] || \
  die "binary is built for $bin_arch but this host is $host_arch (see deploy/raspberry-pi/README.md for cross builds)"

# ---------------------------------------------------------------- packages
apt_install() {
  command -v apt-get >/dev/null 2>&1 || return 1
  log "installing packages with apt: $*"
  DEBIAN_FRONTEND=noninteractive apt-get update -q
  DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends "$@"
}

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  if [[ "$SKIP_FFMPEG" -eq 1 ]]; then
    warn "ffmpeg/ffprobe not found and --skip-ffmpeg given: cameras will not work until they are installed"
  else
    apt_install ffmpeg ca-certificates || \
      die "ffmpeg not found and apt-get is unavailable: install ffmpeg + ffprobe, or re-run with --skip-ffmpeg"
  fi
fi
if ! command -v curl >/dev/null 2>&1 && [[ "$DO_START" -eq 1 ]]; then
  apt_install curl ca-certificates || warn "curl not available: the post-install health check is skipped"
fi

# ---------------------------------------------------------------- user + dirs
nologin_shell="$(command -v nologin || true)"
[[ -n "$nologin_shell" ]] || nologin_shell=/usr/sbin/nologin
if ! getent group "$SERVICE_USER" >/dev/null 2>&1; then
  log "creating group $SERVICE_USER"
  groupadd --system "$SERVICE_USER"
fi
if ! id -u "$SERVICE_USER" >/dev/null 2>&1; then
  log "creating system user $SERVICE_USER"
  useradd --system --gid "$SERVICE_USER" --home-dir "$DATA_DIR" --no-create-home \
          --shell "$nologin_shell" --comment "ANPR service" "$SERVICE_USER"
fi
for group in video render; do
  if getent group "$group" >/dev/null 2>&1; then usermod -aG "$group" "$SERVICE_USER"; fi
done

install -d -m 0755 -o root -g root "$PREFIX" "$PREFIX/bin" "$PREFIX/models" "$PREFIX/lib" "$PREFIX/docs"
install -d -m 0750 -o root -g "$SERVICE_USER" "$CONF_DIR"
install -d -m 0750 -o "$SERVICE_USER" -g "$SERVICE_USER" "$DATA_DIR"

# ---------------------------------------------------------------- files
service_was_active=0
if systemctl is-active --quiet "$UNIT_NAME"; then service_was_active=1; fi

# The new binary is staged and must pass `--version` here before it replaces
# the current one, so a binary that cannot run on this OS is never installed.
install_binary "$BINARY" "$PREFIX/bin/anpr"
log "binary: $BINARY_VERSION"

shopt -s nullglob
# GPU builds (--features cuda / tensorrt) load their ONNX Runtime execution
# providers from shared libraries placed next to the executable.
provider_libs=("$(dirname -- "$BINARY")"/libonnxruntime_providers_*.so)
for f in ${provider_libs[@]+"${provider_libs[@]}"}; do
  copy_if_changed "$f" "$PREFIX/bin/$(basename -- "$f")" 0644
done

if [[ -n "$MODELS_DIR" ]]; then
  model_files=("$MODELS_DIR"/*.onnx "$MODELS_DIR"/*.txt "$MODELS_DIR"/*.json)
  [[ ${#model_files[@]} -gt 0 ]] || warn "no *.onnx/*.txt/*.json files in $MODELS_DIR"
  for f in ${model_files[@]+"${model_files[@]}"}; do
    copy_if_changed "$f" "$PREFIX/models/$(basename -- "$f")" 0644
  done
fi
installed_models=("$PREFIX"/models/*.onnx)
if [[ ${#installed_models[@]} -eq 0 ]]; then
  warn "no models in $PREFIX/models: copy the .onnx files referenced by $CONF_DIR/anpr.toml there"
fi

ORT_DYLIB_TARGET=""
if [[ -n "$ORT_LIB" ]]; then
  ort_dir="$(cd -- "$(dirname -- "$ORT_LIB")" && pwd)"
  for f in "$ort_dir"/libonnxruntime*.so*; do
    link_target=""
    if [[ -L "$f" ]]; then link_target="$(readlink -- "$f")"; fi
    if [[ -n "$link_target" && "$link_target" != */* ]]; then
      ln -sfn -- "$link_target" "$PREFIX/lib/$(basename -- "$f")"
    elif [[ -n "$link_target" ]]; then
      cp -L -- "$f" "$PREFIX/lib/$(basename -- "$f").new.$$"
      chmod 0644 -- "$PREFIX/lib/$(basename -- "$f").new.$$"
      mv -f -- "$PREFIX/lib/$(basename -- "$f").new.$$" "$PREFIX/lib/$(basename -- "$f")"
    else
      copy_if_changed "$f" "$PREFIX/lib/$(basename -- "$f")" 0644
    fi
  done
  ORT_DYLIB_TARGET="$PREFIX/lib/$(basename -- "$ORT_LIB")"
  [[ -e "$ORT_DYLIB_TARGET" ]] || die "failed to install $ORT_DYLIB_TARGET"
fi
shopt -u nullglob

for doc in DEPLOYMENT.md API.md CAMERAS.md; do
  if [[ -f "$BUNDLE_ROOT/docs/$doc" ]]; then copy_if_changed "$BUNDLE_ROOT/docs/$doc" "$PREFIX/docs/$doc" 0644; fi
done

# ---------------------------------------------------------------- config
CONF_FILE="$CONF_DIR/anpr.toml"
if [[ -f "$CONF_FILE" ]]; then
  log "keeping existing $CONF_FILE"
  [[ -z "$NEW_HOST$NEW_PORT" ]] || warn "--host/--port only apply to a new config; edit $CONF_FILE instead"
else
  tmp_conf="$(mktemp)"
  STAGED_FILES+=("$tmp_conf")
  # LF line endings, absolute data_dir and model paths, optional host/port.
  render_config "$CONFIG_SRC" "$tmp_conf" "$DATA_DIR" "$PREFIX" "$NEW_HOST" "$NEW_PORT"
  [[ "$(toml_get storage data_dir "$tmp_conf")" == "$DATA_DIR" ]] || \
    warn "the config template does not use data_dir = \"data\": check that [storage] data_dir in $CONF_FILE is $DATA_DIR (the only directory the service may write)"
  install -m 0640 -o root -g "$SERVICE_USER" "$tmp_conf" "$CONF_FILE"
  rm -f -- "$tmp_conf"
  log "created $CONF_FILE from $CONFIG_SRC (add cameras there or via the API)"
fi

# ---------------------------------------------------------------- env file
ENV_FILE="$CONF_DIR/anpr.env"
gen_key() { od -An -tx1 -N32 /dev/urandom | tr -d ' \n'; }

# set_env KEY VALUE: replace an existing (possibly commented) KEY= line or append.
set_env() {
  local tmp
  tmp="$(mktemp)"
  STAGED_FILES+=("$tmp")
  ANPR_KEY="$1" ANPR_VALUE="$2" awk '
    BEGIN { k = ENVIRON["ANPR_KEY"]; v = ENVIRON["ANPR_VALUE"]; done = 0 }
    { sub(/\r$/, "") }
    $0 ~ "^#?[[:space:]]*" k "=" { if (!done) { print k "=" v; done = 1 }; next }
    { print }
    END { if (!done) print k "=" v }' "$ENV_FILE" > "$tmp"
  install -m 0640 -o root -g "$SERVICE_USER" "$tmp" "$ENV_FILE"
  rm -f -- "$tmp"
}

if [[ ! -f "$ENV_FILE" ]]; then
  tmp_env="$(mktemp)"
  STAGED_FILES+=("$tmp_env")
  cat > "$tmp_env" <<EOF
# Environment for anpr.service (KEY=VALUE per line, no quotes, no 'export').
# Owner root:$SERVICE_USER, mode 0640. Restart after changes: sudo systemctl restart anpr
#
# API keys, comma-separated. Rotation: add the new key, restart, move clients,
# remove the old key, restart. Generate: anpr gen-key   (or: openssl rand -hex 32)
ANPR_API_KEYS=$(gen_key)
#
# Log filter (tracing EnvFilter syntax), e.g. info | debug | info,anpr=debug
ANPR_LOG=info
#
# Config overrides (full list in $PREFIX/docs/DEPLOYMENT.md), e.g.:
# ANPR_SERVER_PUBLIC_BASE_URL=https://anpr.example.com
# ANPR_ENGINE_DEVICE=cpu
#
# Only for binaries built with the cargo feature load-dynamic:
# ORT_DYLIB_PATH=$PREFIX/lib/libonnxruntime.so
EOF
  install -m 0640 -o root -g "$SERVICE_USER" "$tmp_env" "$ENV_FILE"
  rm -f -- "$tmp_env"
  log "created $ENV_FILE with a new random API key (view: sudo grep ANPR_API_KEYS $ENV_FILE)"
else
  log "keeping existing $ENV_FILE"
  chown root:"$SERVICE_USER" "$ENV_FILE"
  chmod 0640 "$ENV_FILE"
fi
if [[ -n "$ORT_DYLIB_TARGET" ]]; then
  set_env ORT_DYLIB_PATH "$ORT_DYLIB_TARGET"
  log "ORT_DYLIB_PATH=$ORT_DYLIB_TARGET written to $ENV_FILE"
fi

# ---------------------------------------------------------------- systemd
copy_if_changed "$SCRIPT_DIR/anpr.service" "$UNIT_DEST" 0644
systemctl daemon-reload
if [[ "$DO_ENABLE" -eq 1 ]]; then
  systemctl enable --quiet "$UNIT_NAME"
  log "enabled $UNIT_NAME at boot"
fi

# Same user, working directory and environment file as the service, for `anpr check`.
CHECK_CMD="sudo systemd-run --quiet --pipe --wait --uid=$SERVICE_USER --gid=$SERVICE_USER -p WorkingDirectory=$DATA_DIR -p EnvironmentFile=$CONF_DIR/anpr.env $PREFIX/bin/anpr check -c $CONF_DIR/anpr.toml"

if [[ "$DO_START" -eq 0 ]]; then
  log "not starting (--no-start). Start with: sudo systemctl start anpr"
else
  if [[ "$service_was_active" -eq 1 ]]; then log "restarting $UNIT_NAME"; else log "starting $UNIT_NAME"; fi
  systemctl restart "$UNIT_NAME"

  # Environment overrides (anpr.env) win over anpr.toml, as in the service.
  port="$(env_get ANPR_SERVER_PORT "$ENV_FILE")"; [[ -n "$port" ]] || port="$(toml_get server port "$CONF_FILE")"
  if [[ -n "$port" && ! "$port" =~ ^[0-9]+$ ]]; then warn "unexpected [server] port '$port'; probing 8090"; fi
  host="$(env_get ANPR_SERVER_HOST "$ENV_FILE")"; [[ -n "$host" ]] || host="$(toml_get server host "$CONF_FILE")"
  # Built-in TLS ([server] tls_cert): probe over https without verifying the
  # certificate (it is issued for the public name, not for this address).
  tls_cert="$(env_get ANPR_SERVER_TLS_CERT "$ENV_FILE")"; [[ -n "$tls_cert" ]] || tls_cert="$(toml_get server tls_cert "$CONF_FILE")"
  scheme=http; curl_tls=()
  if [[ -n "$tls_cert" ]]; then scheme=https; curl_tls=(--insecure); fi
  url="$(health_url "$host" "$port" "$scheme")"

  if command -v curl >/dev/null 2>&1; then
    log "waiting up to ${HEALTH_TIMEOUT}s for $url"
    deadline=$(( $(date +%s) + HEALTH_TIMEOUT ))
    healthy=0
    while [[ "$(date +%s)" -lt "$deadline" ]]; do
      if curl -fsS --max-time 3 ${curl_tls[@]+"${curl_tls[@]}"} "$url" >/dev/null 2>&1; then healthy=1; break; fi
      restarts="$(systemctl show -p NRestarts --value "$UNIT_NAME" 2>/dev/null || echo 0)"
      if ! systemctl is-active --quiet "$UNIT_NAME" && [[ "${restarts:-0}" =~ ^[0-9]+$ ]] && (( restarts > 3 )); then
        break
      fi
      sleep 2
    done
    if [[ "$healthy" -ne 1 ]]; then
      journalctl -u "$UNIT_NAME" -n 40 --no-pager >&2 || true
      die "service did not become healthy at $url (logs above). Validate with: $CHECK_CMD"
    fi
    log "healthy: $(curl -fsS --max-time 3 ${curl_tls[@]+"${curl_tls[@]}"} "$url" || true)"
  else
    warn "curl missing: check health manually: curl $url"
  fi
fi

cat <<EOF

ANPR installed.
  binary     $PREFIX/bin/anpr
  models     $PREFIX/models
  config     $CONF_FILE
  secrets    $ENV_FILE   (API key: sudo grep ANPR_API_KEYS $ENV_FILE)
  data       $DATA_DIR
  logs       journalctl -u anpr -f
  validate   $CHECK_CMD
Next: add cameras to $CONF_FILE (or POST /v1/cameras), open the firewall for the
API port or put Caddy/nginx in front (deploy/caddy, deploy/nginx, docs/DEPLOYMENT.md).
EOF
