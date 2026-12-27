#!/usr/bin/env bash
# Unit tests for deploy/linux/install-lib.sh (the helpers of install.sh and
# raspberry-pi/setup.sh). No root, systemd or network needed.
#
#   bash deploy/tests/test_install_lib.sh
#
# Runs on Linux and on Windows (Git Bash / MSYS2). There, awk and sed are told
# to keep carriage returns (BINMODE=3, sed -b) so that CRLF handling is tested
# with Linux semantics instead of being hidden by text-mode I/O.
set -uo pipefail

TESTS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="$(cd -- "$TESTS_DIR/.." && pwd)"
LIB="$DEPLOY_DIR/linux/install-lib.sh"

case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    awk() { command awk -v BINMODE=3 "$@"; }
    sed() { command sed -b "$@"; }
    ON_WINDOWS=1 ;;
  *) ON_WINDOWS=0 ;;
esac

WORK="$(mktemp -d)"
cleanup() { rm -rf -- "$WORK"; }
trap cleanup EXIT

PASS=0
FAIL=0
pass() { PASS=$((PASS + 1)); }
fail() { FAIL=$((FAIL + 1)); printf 'FAIL: %s\n' "$*" >&2; }

# assert_eq NAME EXPECTED ACTUAL
assert_eq() {
  if [[ "$2" == "$3" ]]; then pass; else fail "$1: expected [$(printf '%q' "$2")], got [$(printf '%q' "$3")]"; fi
}
# assert_true NAME COMMAND...
assert_true() {
  local name="$1"; shift
  if "$@"; then pass; else fail "$name"; fi
}
# assert_false NAME COMMAND...
assert_false() {
  local name="$1"; shift
  if "$@"; then fail "$name"; else pass; fi
}
# assert_contains NAME NEEDLE HAYSTACK
assert_contains() {
  if [[ "$3" == *"$2"* ]]; then pass; else fail "$1: [$2] not found in [$3]"; fi
}
# has_cr FILE: true if FILE contains a carriage return. (tr, not grep: grep
# ignores CRs on Windows.)
has_cr() { [[ "$(tr -cd '\r' < "$1" | wc -c)" -gt 0 ]]; }
to_crlf() { sed 's/$/\r/' -- "$1" > "$2"; }
# get COMMAND...: output of a helper, read back from a file. A carriage return
# in it is shown as <CR> (bash on Windows removes CRs from $(...) output, which
# would hide exactly the bug these tests are about).
get() {
  "$@" > "$WORK/get.out"
  if has_cr "$WORK/get.out"; then printf '<CR>'; fi
  tr -d '\r' < "$WORK/get.out"
}

# shellcheck source=../linux/install-lib.sh
. "$LIB"

# ------------------------------------------------------------- line endings
# A CRLF script fails on Linux before it runs ("bash\r: No such file").
for script in "$DEPLOY_DIR/linux/install.sh" "$DEPLOY_DIR/linux/install-lib.sh" \
              "$DEPLOY_DIR/raspberry-pi/setup.sh" "$TESTS_DIR/test_install_lib.sh"; do
  assert_false "no CR characters in ${script#"$DEPLOY_DIR"/}" has_cr "$script"
done

# ------------------------------------------------------------- toml_get
cat > "$WORK/a.toml" <<'EOF'
# comment port = 1
[server]  # main section
host = "0.0.0.0"     # bind address
port = 8090
port_extra = 1
tls_cert = ''
name = 'single # not a comment'

[auth]
port = 9999
enabled = true   # trailing comment

[[cameras]]
id = "gate1"
EOF
to_crlf "$WORK/a.toml" "$WORK/a_crlf.toml"
assert_true "CRLF fixture really has CR" has_cr "$WORK/a_crlf.toml"

for f in a.toml a_crlf.toml; do
  assert_eq "toml_get port ($f)" "8090" "$(get toml_get server port "$WORK/$f")"
  assert_eq "toml_get host ($f)" "0.0.0.0" "$(get toml_get server host "$WORK/$f")"
  assert_eq "toml_get empty single-quoted ($f)" "" "$(get toml_get server tls_cert "$WORK/$f")"
  assert_eq "toml_get '#' inside quotes ($f)" "single # not a comment" "$(get toml_get server name "$WORK/$f")"
  assert_eq "toml_get other section ($f)" "9999" "$(get toml_get auth port "$WORK/$f")"
  assert_eq "toml_get unquoted + comment ($f)" "true" "$(get toml_get auth enabled "$WORK/$f")"
  assert_eq "toml_get missing key ($f)" "" "$(get toml_get server missing "$WORK/$f")"
  assert_eq "toml_get missing section ($f)" "" "$(get toml_get storage data_dir "$WORK/$f")"
done
assert_eq "toml_get missing file" "" "$(get toml_get server port "$WORK/nope.toml")"
assert_true "toml_get missing file succeeds" toml_get server port "$WORK/nope.toml"

# ------------------------------------------------------------- env_get
cat > "$WORK/a.env" <<'EOF'
# ANPR_SERVER_PORT=1111
; ANPR_SERVER_PORT=2222
ANPR_SERVER_PORT=9000
ANPR_SERVER_PORTX=1
export ANPR_SERVER_HOST = "::"
ANPR_API_KEYS='k1,k2'
ANPR_LOG=info
ANPR_LOG=debug
EOF
to_crlf "$WORK/a.env" "$WORK/a_crlf.env"
for f in a.env a_crlf.env; do
  assert_eq "env_get port ($f)" "9000" "$(get env_get ANPR_SERVER_PORT "$WORK/$f")"
  assert_eq "env_get export + spaces + quotes ($f)" "::" "$(get env_get ANPR_SERVER_HOST "$WORK/$f")"
  assert_eq "env_get single quotes ($f)" "k1,k2" "$(get env_get ANPR_API_KEYS "$WORK/$f")"
  assert_eq "env_get last assignment wins ($f)" "debug" "$(get env_get ANPR_LOG "$WORK/$f")"
  assert_eq "env_get missing ($f)" "" "$(get env_get ANPR_SERVER_TLS_CERT "$WORK/$f")"
done
assert_eq "env_get missing file" "" "$(get env_get ANPR_LOG "$WORK/nope.env")"

# ------------------------------------------------------------- health_url
assert_eq "health_url wildcard v4" "http://127.0.0.1:8090/v1/health" "$(health_url 0.0.0.0 8090)"
assert_eq "health_url empty host/port" "http://127.0.0.1:8090/v1/health" "$(health_url "" "")"
assert_eq "health_url wildcard v6" "http://[::1]:8090/v1/health" "$(health_url "::" 8090)"
assert_eq "health_url bracketed wildcard v6" "http://[::1]:8090/v1/health" "$(health_url "[::]" 8090)"
assert_eq "health_url v6 literal" "http://[fd00::5]:9000/v1/health" "$(health_url "fd00::5" 9000)"
assert_eq "health_url https" "https://192.168.1.5:8443/v1/health" "$(health_url 192.168.1.5 8443 https)"
assert_eq "health_url invalid port" "http://127.0.0.1:8090/v1/health" "$(health_url 0.0.0.0 abc)"
assert_eq "health_url port 0" "http://127.0.0.1:8090/v1/health" "$(health_url 0.0.0.0 0)"
assert_eq "health_url port too large" "http://127.0.0.1:8090/v1/health" "$(health_url 0.0.0.0 70000)"
assert_eq "health_url leading zero" "http://127.0.0.1:8090/v1/health" "$(health_url 0.0.0.0 08090)"
port_cr=$'8090\r'   # (set outside $(...): bash on Windows drops CRs written inside it)
assert_eq "health_url carriage return" "http://127.0.0.1:8090/v1/health" "$(get health_url 0.0.0.0 "$port_cr")"

# The reviewer's scenario: install.sh reads host/port from CRLF files.
crlf_host="$(get toml_get server host "$WORK/a_crlf.toml")"
crlf_port="$(get env_get ANPR_SERVER_PORT "$WORK/a_crlf.env")"
crlf_url="$(get health_url "$crlf_host" "$crlf_port")"
assert_eq "health_url from CRLF config + env" "http://127.0.0.1:9000/v1/health" "$crlf_url"

# ------------------------------------------------------------- valid_host
for h in 0.0.0.0 127.0.0.1 "::" "[::]" "[::1]" anpr.example.com my-host_1; do
  assert_true "valid_host accepts $h" valid_host "$h"
done
for h in "" "a b" "a;b" 'a"b' "a/b" '$(id)' "a'b" "host:80/x"; do
  assert_false "valid_host rejects [$h]" valid_host "$h"
done

# ------------------------------------------------------------- render_config
cat > "$WORK/tpl.toml" <<'EOF'
[server]
host = "0.0.0.0"   # all interfaces
port = 8090

[models]
detector = "models/anpr_det.onnx"
# detector = "models/anpr_det_416.onnx"
ocr = "models/anpr_ocr_nrtr.onnx"

[storage]
data_dir = "data"

[other]
data_dir = "data"
host = "keep"
EOF
to_crlf "$WORK/tpl.toml" "$WORK/tpl_crlf.toml"
for f in tpl.toml tpl_crlf.toml; do
  out="$WORK/out_$f"
  render_config "$WORK/$f" "$out" /var/lib/anpr /opt/anpr "" ""
  assert_false "render_config output has no CR ($f)" has_cr "$out"
  assert_eq "render_config data_dir ($f)" "/var/lib/anpr" "$(get toml_get storage data_dir "$out")"
  assert_eq "render_config other section untouched ($f)" "data" "$(get toml_get other data_dir "$out")"
  assert_eq "render_config detector ($f)" "/opt/anpr/models/anpr_det.onnx" "$(get toml_get models detector "$out")"
  assert_eq "render_config ocr ($f)" "/opt/anpr/models/anpr_ocr_nrtr.onnx" "$(get toml_get models ocr "$out")"
  assert_true "render_config rewrites commented paths ($f)" grep -q '^# detector = "/opt/anpr/models/anpr_det_416.onnx"$' "$out"
  assert_eq "render_config keeps host ($f)" "0.0.0.0" "$(get toml_get server host "$out")"
  assert_eq "render_config keeps port ($f)" "8090" "$(get toml_get server port "$out")"

  render_config "$WORK/$f" "$out" /var/lib/anpr /opt/anpr "127.0.0.1" "9000"
  assert_eq "render_config sets host ($f)" "127.0.0.1" "$(get toml_get server host "$out")"
  assert_eq "render_config sets port ($f)" "9000" "$(get toml_get server port "$out")"
  assert_eq "render_config host only in [server] ($f)" "keep" "$(get toml_get other host "$out")"
done

# The shipped templates render to the installed layout.
for tpl in "$DEPLOY_DIR/anpr.example.toml" "$DEPLOY_DIR/raspberry-pi/anpr.pi.toml"; do
  name="${tpl#"$DEPLOY_DIR"/}"
  out="$WORK/rendered.toml"
  render_config "$tpl" "$out" /var/lib/anpr /opt/anpr "[::]" "8091"
  assert_eq "$name: data_dir" "/var/lib/anpr" "$(get toml_get storage data_dir "$out")"
  # every model path (plate and vehicle detector) ends up under the install prefix
  for key in detector vehicle_detector; do
    path="$(get toml_get models "$key" "$out")"
    assert_contains "$name: $key under /opt/anpr/models" "/opt/anpr/models/" "${path:0:17}"
    assert_contains "$name: $key is an .onnx file" ".onnx" "$path"
  done
  assert_eq "$name: host" "[::]" "$(get toml_get server host "$out")"
  assert_eq "$name: port" "8091" "$(get toml_get server port "$out")"
  assert_false "$name: no relative model paths left" grep -q '"models/' "$out"
done

# ------------------------------------------------------------- elf_machine
printf '\177ELF\002\001\001\000\000\000\000\000\000\000\000\000\002\000\267\000' > "$WORK/arm64.bin"
printf '\177ELF\002\001\001\000\000\000\000\000\000\000\000\000\002\000\076\000' > "$WORK/x64.bin"
printf '#!/bin/sh\necho hi\n' > "$WORK/script.sh"
assert_eq "elf_machine aarch64" "aarch64" "$(elf_machine "$WORK/arm64.bin")"
assert_eq "elf_machine x86_64" "x86_64" "$(elf_machine "$WORK/x64.bin")"
assert_eq "elf_machine non-ELF" "not-elf" "$(elf_machine "$WORK/script.sh")"

# ------------------------------------------------------------- copy_if_changed
printf 'one\n' > "$WORK/src.txt"
log_out="$(copy_if_changed "$WORK/src.txt" "$WORK/dst.txt" 0644)"
assert_eq "copy_if_changed copies" "one" "$(cat "$WORK/dst.txt")"
assert_contains "copy_if_changed logs a copy" "installed $WORK/dst.txt" "$log_out"
log_out="$(copy_if_changed "$WORK/src.txt" "$WORK/dst.txt" 0644)"
assert_eq "copy_if_changed skips identical files" "" "$log_out"
if [[ "$ON_WINDOWS" -eq 0 ]]; then
  assert_eq "copy_if_changed mode" "644" "$(stat -c %a "$WORK/dst.txt")"
fi

# ------------------------------------------------------------- install_binary
# Stand-ins for anpr: a working build, a newer working build, a build for a
# newer glibc and one that fails for another reason.
make_stub() { # make_stub FILE EXIT_CODE MESSAGE (stdout on success, stderr on failure)
  local redirect=""
  printf '%s\n' "$3" > "$1.msg"
  if [[ "$2" -ne 0 ]]; then redirect=" >&2"; fi
  printf '#!/bin/sh\ncat "%s"%s\nexit %s\n' "$1.msg" "$redirect" "$2" > "$1"
  chmod 0755 "$1"
}
make_stub "$WORK/anpr-old" 0 "anpr 0.9.0"
make_stub "$WORK/anpr-new" 0 "anpr 1.0.0"
make_stub "$WORK/anpr-glibc" 1 "./anpr: /lib/aarch64-linux-gnu/libc.so.6: version \`GLIBC_2.39' not found (required by ./anpr)"
make_stub "$WORK/anpr-broken" 3 "boom"

bin_dir="$WORK/opt/bin"
mkdir -p "$bin_dir"
dest="$bin_dir/anpr"
staged_left() { compgen -G "$bin_dir/anpr.new.*" >/dev/null; }

# Fresh install.
out="$(install_binary "$WORK/anpr-old" "$dest"; printf 'version=%s' "$BINARY_VERSION")"
assert_eq "install_binary fresh: content" "$(cat "$WORK/anpr-old")" "$(cat "$dest")"
assert_contains "install_binary fresh: version" "version=anpr 0.9.0" "$out"
assert_false "install_binary fresh: no .prev" test -e "$dest.prev"
assert_false "install_binary fresh: no staged file left" staged_left

# A binary that cannot run here (glibc too old) must not replace the working one.
out="$( (install_binary "$WORK/anpr-glibc" "$dest") 2>&1 )"; status=$?
assert_false "install_binary glibc: fails" test "$status" -eq 0
assert_contains "install_binary glibc: explains" "needs a newer glibc/libstdc++ than this OS provides" "$out"
assert_contains "install_binary glibc: shows loader output" "GLIBC_2.39" "$out"
assert_eq "install_binary glibc: installed binary unchanged" "$(cat "$WORK/anpr-old")" "$(cat "$dest")"
assert_false "install_binary glibc: no .prev" test -e "$dest.prev"
assert_false "install_binary glibc: no staged file left" staged_left

# Other failures behave the same.
out="$( (install_binary "$WORK/anpr-broken" "$dest") 2>&1 )"; status=$?
assert_false "install_binary broken: fails" test "$status" -eq 0
assert_contains "install_binary broken: explains" "failed, so it was not installed" "$out"
assert_eq "install_binary broken: installed binary unchanged" "$(cat "$WORK/anpr-old")" "$(cat "$dest")"
assert_false "install_binary broken: no staged file left" staged_left

# Upgrade: the previous binary is kept as .prev.
out="$(install_binary "$WORK/anpr-new" "$dest"; printf 'version=%s' "$BINARY_VERSION")"
assert_eq "install_binary upgrade: new content" "$(cat "$WORK/anpr-new")" "$(cat "$dest")"
assert_eq "install_binary upgrade: previous kept" "$(cat "$WORK/anpr-old")" "$(cat "$dest.prev")"
assert_contains "install_binary upgrade: version" "version=anpr 1.0.0" "$out"
assert_false "install_binary upgrade: no staged file left" staged_left

# Same binary again: nothing changes, .prev still holds the older one.
out="$(install_binary "$WORK/anpr-new" "$dest")"
assert_contains "install_binary unchanged: logged" "binary unchanged" "$out"
assert_eq "install_binary unchanged: .prev untouched" "$(cat "$WORK/anpr-old")" "$(cat "$dest.prev")"

# remove_staged_files cleans up what an interrupted install left behind.
STAGED_FILES=("$bin_dir/anpr.new.4242")
: > "$bin_dir/anpr.new.4242"
remove_staged_files
assert_false "remove_staged_files removes leftovers" staged_left
STAGED_FILES=()

# ------------------------------------------------------------- scripts
out="$(bash "$DEPLOY_DIR/linux/install.sh" --help 2>&1)"; status=$?
assert_eq "install.sh --help exit status" "0" "$status"
assert_contains "install.sh --help usage" "--ort-lib PATH" "$out"
out="$(bash "$DEPLOY_DIR/linux/install.sh" --no-such-option 2>&1)"; status=$?
assert_false "install.sh rejects unknown options" test "$status" -eq 0
assert_contains "install.sh names the bad option" "unknown option: --no-such-option" "$out"
out="$(bash "$DEPLOY_DIR/raspberry-pi/setup.sh" --help 2>&1)"; status=$?
assert_eq "setup.sh --help exit status" "0" "$status"
assert_contains "setup.sh --help usage" "--ort MODE" "$out"

printf '%d passed, %d failed\n' "$PASS" "$FAIL"
[[ "$FAIL" -eq 0 ]]
