# shellcheck shell=bash
# Helpers for deploy/linux/install.sh, kept in their own file so that
# deploy/tests/test_install_lib.sh can test them without root or systemd.
#
# Every function only touches the paths passed to it. Config readers accept
# LF and CRLF line endings (files edited on Windows). Needs bash 4.2+, awk,
# cmp and install.

: "${LOG_PREFIX:=[anpr-install]}"

# Temporary and staged files; install.sh removes leftovers on exit.
STAGED_FILES=()

log()  { printf '%s %s\n' "$LOG_PREFIX" "$*"; }
warn() { printf '%s WARNING: %s\n' "$LOG_PREFIX" "$*" >&2; }
die()  { printf '%s ERROR: %s\n' "$LOG_PREFIX" "$*" >&2; exit 1; }

# remove_staged_files: delete the files listed in STAGED_FILES that are still
# there (temporary files, binaries staged by install_binary that were not moved
# into place after an interrupted or failed install).
remove_staged_files() {
  local f
  for f in ${STAGED_FILES[@]+"${STAGED_FILES[@]}"}; do
    if [[ -e "$f" ]]; then rm -f -- "$f"; fi
  done
  return 0
}

# valid_host ADDR: true for an IP literal or host name usable as [server] host
# (letters, digits, . : _ - and the brackets of IPv6 literals such as [::]).
valid_host() {
  local re='^[][0-9A-Za-z.:_-]+$'
  [[ -n "$1" && "$1" =~ $re ]]
}

# toml_get SECTION KEY FILE: value of KEY in [SECTION] of a TOML file written in
# the style of the shipped configs (one `key = value` per line). Quotes and
# trailing comments are removed. Prints nothing when the key or file is absent.
toml_get() {
  [[ -f "$3" ]] || return 0
  ANPR_SEC="$1" ANPR_KEY="$2" awk '
    function trim(s) { sub(/^[[:space:]]+/, "", s); sub(/[[:space:]]+$/, "", s); return s }
    BEGIN { sec = ENVIRON["ANPR_SEC"]; key = ENVIRON["ANPR_KEY"] }
    { sub(/\r$/, "") }
    /^[[:space:]]*\[/ {
      header = $0; sub(/#.*$/, "", header)
      insec = (trim(header) == "[" sec "]")
      next
    }
    insec && index(trim($0), key) == 1 {
      line = trim($0)
      rest = trim(substr(line, length(key) + 1))
      if (substr(rest, 1, 1) != "=") next
      v = trim(substr(rest, 2))
      q = substr(v, 1, 1)
      if (q == "\"" || q == "\047") {
        v = substr(v, 2); i = index(v, q)
        if (i > 0) v = substr(v, 1, i - 1)
      } else {
        sub(/#.*$/, "", v); v = trim(v)
      }
      print v
      exit
    }' "$3"
}

# env_get KEY FILE: value of KEY in a systemd EnvironmentFile (the last
# assignment wins, as in systemd). Comment lines (# or ;), an `export ` prefix,
# spaces around `=` and one pair of surrounding quotes are ignored.
env_get() {
  [[ -f "$2" ]] || return 0
  ANPR_KEY="$1" awk '
    function trim(s) { sub(/^[[:space:]]+/, "", s); sub(/[[:space:]]+$/, "", s); return s }
    BEGIN { key = ENVIRON["ANPR_KEY"]; found = 0 }
    { sub(/\r$/, "") }
    /^[[:space:]]*[#;]/ { next }
    {
      line = trim($0)
      sub(/^export[[:space:]]+/, "", line)
      if (index(line, key) != 1) next
      rest = trim(substr(line, length(key) + 1))
      if (substr(rest, 1, 1) != "=") next
      v = trim(substr(rest, 2))
      n = length(v)
      if (n >= 2 && ((substr(v, 1, 1) == "\"" && substr(v, n, 1) == "\"") ||
                     (substr(v, 1, 1) == "\047" && substr(v, n, 1) == "\047"))) {
        v = substr(v, 2, n - 2)
      }
      value = v; found = 1
    }
    END { if (found) print value }' "$2"
}

# render_config SRC DEST DATA_DIR PREFIX [HOST] [PORT]: write the initial
# anpr.toml from a template: LF line endings, [storage] data_dir = "data"
# replaced by DATA_DIR, every "models/..." path moved under PREFIX/models, and
# [server] host/port replaced when HOST/PORT are given.
render_config() {
  local src="$1" dest="$2"
  ANPR_DATA_DIR="$3" ANPR_PREFIX="$4" ANPR_HOST="${5:-}" ANPR_PORT="${6:-}" awk '
    function trim(s) { sub(/^[[:space:]]+/, "", s); sub(/[[:space:]]+$/, "", s); return s }
    BEGIN {
      data_dir = ENVIRON["ANPR_DATA_DIR"]; prefix = ENVIRON["ANPR_PREFIX"]
      host = ENVIRON["ANPR_HOST"]; port = ENVIRON["ANPR_PORT"]
    }
    { sub(/\r$/, "") }
    /^[[:space:]]*\[/ { header = $0; sub(/#.*$/, "", header); section = trim(header) }
    section == "[storage]" && $0 ~ /^data_dir[[:space:]]*=[[:space:]]*"data"/ {
      print "data_dir = \"" data_dir "\""; next
    }
    section == "[server]" && host != "" && $0 ~ /^host[[:space:]]*=/ {
      print "host = \"" host "\""; next
    }
    section == "[server]" && port != "" && $0 ~ /^port[[:space:]]*=/ {
      print "port = " port; next
    }
    {
      line = $0; out = ""
      while ((i = index(line, "\"models/")) > 0) {
        out = out substr(line, 1, i) prefix "/models/"
        line = substr(line, i + 8)
      }
      print out line
    }' "$src" > "$dest"
}

# health_url HOST PORT [SCHEME]: URL that reaches the local service. Wildcard
# binds are probed on the loopback address of the same family (0.0.0.0 ->
# 127.0.0.1, :: -> [::1]); IPv6 literals get brackets; a missing or invalid
# port falls back to 8090.
health_url() {
  local host="$1" port="$2" scheme="${3:-http}"
  case "$host" in
    ""|"0.0.0.0") host="127.0.0.1" ;;
    "::"|"[::]") host="[::1]" ;;
  esac
  if [[ "$host" == *:* && "$host" != \[* ]]; then host="[$host]"; fi
  if ! [[ "$port" =~ ^[0-9]+$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then port=8090; fi
  printf '%s://%s:%s/v1/health\n' "$scheme" "$host" "$((10#$port))"
}

# elf_machine FILE: x86_64 | aarch64 | arm | unknown-<hex> | not-elf
elf_machine() {
  local magic machine
  magic="$(od -An -c -N4 -- "$1" | tr -d ' \n')"
  [[ "$magic" == "177ELF" ]] || { echo "not-elf"; return 0; }
  # e_machine: 2 bytes at offset 18, little endian.
  machine="$(od -An -tx1 -j18 -N2 -- "$1" | tr -d ' \n')"
  case "$machine" in
    3e00) echo "x86_64" ;;
    b700) echo "aarch64" ;;
    2800) echo "arm" ;;
    *)    echo "unknown-$machine" ;;
  esac
}

# copy_if_changed SRC DEST MODE: atomically install SRC as DEST (root-owned when
# run as root) unless DEST already has the same content.
copy_if_changed() {
  if [[ -f "$2" ]] && cmp -s -- "$1" "$2"; then return 0; fi
  install -m "$3" -- "$1" "$2.new.$$"
  if [[ "$(id -u)" -eq 0 ]]; then chown root:root -- "$2.new.$$"; fi
  mv -f -- "$2.new.$$" "$2"
  log "installed $2"
}

# run_version EXE: output of `EXE --version` (stdout + stderr); exit status of
# the program (124 after a 30 s timeout).
run_version() {
  if command -v timeout >/dev/null 2>&1; then
    timeout 30 "$1" --version 2>&1
  else
    "$1" --version 2>&1
  fi
}

# install_binary SRC DEST: install the anpr executable without ever leaving a
# broken DEST behind. The new file is staged next to DEST and has to answer
# --version (which fails for a wrong architecture, a too-old glibc/libstdc++
# or a missing shared library) BEFORE it replaces DEST; the replaced file is
# kept as DEST.prev. On failure nothing is changed and the function dies.
# Sets BINARY_VERSION to the --version output.
install_binary() {
  local src="$1" dest="$2" staging out
  BINARY_VERSION=""
  if [[ -f "$dest" ]] && cmp -s -- "$src" "$dest"; then
    if ! out="$(run_version "$dest")"; then
      die "the installed $dest (unchanged) does not run; nothing was changed. Output: $out"
    fi
    log "binary unchanged: $dest"
    BINARY_VERSION="$out"
    return 0
  fi
  staging="$dest.new.$$"
  STAGED_FILES+=("$staging")
  install -m 0755 -- "$src" "$staging"
  if [[ "$(id -u)" -eq 0 ]]; then chown root:root -- "$staging"; fi
  if ! out="$(run_version "$staging")"; then
    rm -f -- "$staging"
    if grep -q 'GLIBC' <<<"$out"; then
      die "$src needs a newer glibc/libstdc++ than this OS provides ($(getconf GNU_LIBC_VERSION 2>/dev/null || echo 'glibc version unknown')); nothing was changed.
Builds with the bundled ONNX Runtime need a current distribution (Debian 13, Ubuntu 24.04, Raspberry Pi OS Trixie).
On older systems build with --features load-dynamic and pass --ort-lib (see deploy/raspberry-pi/README.md, section 3).
Output: $out"
    fi
    die "'$src --version' failed, so it was not installed; nothing was changed. Output: $out"
  fi
  if [[ -f "$dest" ]]; then
    cp -p -- "$dest" "$dest.prev"
    log "previous binary kept as $dest.prev (rollback: docs/DEPLOYMENT.md, section 11)"
  fi
  mv -f -- "$staging" "$dest"
  log "installed $dest"
  BINARY_VERSION="$out"
}
