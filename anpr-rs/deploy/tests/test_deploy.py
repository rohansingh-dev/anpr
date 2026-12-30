"""Consistency tests for deploy/ and docs/ (Python 3.11+, standard library only).

    python -B -m unittest discover -s deploy/tests -v

They check what a reviewer would otherwise check by hand:

* line endings and encodings (a CRLF shell script does not run on Linux);
* the shipped configs parse, use only keys the service knows, and the example
  shows every setting with its real built-in default (read from the Rust
  sources, not from a copy);
* the environment variables documented are exactly the ones the service reads;
* ONNX Runtime SHA-256 values are the official ones, everywhere;
* the proxy configs keep API keys out of their logs, the container image can
  load ONNX Runtime in load-dynamic builds, the systemd GPU drop-in works;
* the SSE client in docs/API.md neither loses nor duplicates events (run
  against a simulated server);
* the shell helpers (test_install_lib.sh) and the Windows installer helpers
  (Test-WindowsInstall.ps1) pass, where bash / Windows PowerShell exist.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tomllib
import types
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
DEPLOY = TESTS.parent
ROOT = DEPLOY.parent
DOCS = ROOT / "docs"
CRATES = ROOT / "crates"

# SHA-256 of the official microsoft/onnxruntime release assets
# onnxruntime-linux-<arch>-<version>.tgz, from the GitHub release metadata
# (checked 2026-12-22). Every digest in deploy/ and docs/ must come from here.
ORT_SHA256 = {
    ("aarch64", "1.31.0"): "c5b8b3cca31f3d643a3b313b8f42e2d0f16a4fcefd02cda343d97bd5306afaab",
    ("aarch64", "1.31.1"): "5317505e2da99be65f8e2775ba3c2afd6d2961fd78aba1bd8f56159f48820c78",
    ("aarch64", "1.32.0"): "81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939",
    ("x64", "1.31.0"): "cc5c72baf5ae5c8238a6841f0897227be2d02826b9cf98eaf02fdefaeeb03a57",
    ("x64", "1.31.1"): "c849e36a1ef3e22d4ff217b9d1ce4a3cf5b9467b975610913ae959ad5b16bdc9",
    ("x64", "1.32.0"): "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503",
    ("x64-gpu_cuda12", "1.31.0"): "62d3af5269af2143b5d37494337573f1ffb8885f3ad7477ae0cb1cc79c8dedfd",
    ("x64-gpu_cuda12", "1.31.1"): "57cd51f677eca19a269cdba31b0c16c15d73a8feea41f170aa8b750447ab1f70",
    ("x64-gpu_cuda12", "1.32.0"): "78d4893569fb3a9ed61cb860a89241133c33e09b08d25043a1b6e72bd918099b",
    ("x64-gpu_cuda13", "1.31.1"): "b2146862e691f7e338f5aff9c7a9a5567c2ca57cf01442a1adb3a13bf62d9095",
}

# Windows-native files that may use CRLF (see the .gitattributes files).
CRLF_ALLOWED = {".ps1", ".cs"}

CONFIG_FILES = [
    DEPLOY / "anpr.example.toml",
    DEPLOY / "raspberry-pi" / "anpr.pi.toml",
    DEPLOY / "docker" / "anpr.toml",
]


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def text_files() -> list[Path]:
    files = []
    for base in (DEPLOY, DOCS):
        for path in sorted(base.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                files.append(path)
    return files


# --------------------------------------------------------------------------- Rust source reader
#
# Reads the `impl Default` blocks of the config structs so that the example
# config is compared with the code. It understands literals, String/Vec
# constructors, Some/None and constants; anything else is UNKNOWN, and a test
# that needs such a value fails instead of passing silently.

UNKNOWN = object()


def strip_rust_comments(src: str) -> str:
    """Remove // comments (outside string literals) and /* */ blocks."""
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    out = []
    for line in src.splitlines():
        in_str = False
        i = 0
        while i < len(line):
            c = line[i]
            if in_str:
                if c == "\\":
                    i += 2
                    continue
                if c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif line.startswith("//", i):
                line = line[:i]
                break
            i += 1
        out.append(line)
    return "\n".join(out)


def matching_block(src: str, open_idx: int) -> str:
    """Text between the bracket at open_idx and its matching closing bracket."""
    depth = 0
    in_str = False
    i = open_idx
    while i < len(src):
        c = src[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[(":
            depth += 1
        elif c in "}])":
            depth -= 1
            if depth == 0:
                return src[open_idx + 1 : i]
        i += 1
    raise ValueError("unbalanced brackets")


def split_top_level(text: str) -> list[str]:
    """Split on commas that are not nested in brackets or strings."""
    parts, cur, depth, in_str, i = [], [], 0, False, 0
    while i < len(text):
        c = text[i]
        if in_str:
            cur.append(c)
            if c == "\\" and i + 1 < len(text):
                cur.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            cur.append(c)
        elif c in "{[(":
            depth += 1
            cur.append(c)
        elif c in "}])":
            depth -= 1
            cur.append(c)
        elif c == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


class RustSource:
    def __init__(self, relpath: str):
        self.path = CRATES / relpath
        self.src = strip_rust_comments(read(self.path))

    def struct_fields(self, name: str) -> list[str]:
        m = re.search(r"\bstruct\s+%s\s*\{" % re.escape(name), self.src)
        if not m:
            raise AssertionError(f"struct {name} not found in {self.path}")
        body = matching_block(self.src, m.end() - 1)
        return re.findall(r"^\s*pub\s+(\w+)\s*:", body, re.M)

    def const(self, name: str):
        m = re.search(r"\bconst\s+%s\s*:[^=]+=\s*([^;]+);" % re.escape(name), self.src)
        return self.expr(m.group(1)) if m else UNKNOWN

    def expr(self, e: str):
        e = e.strip()
        if e in ("true", "false"):
            return e == "true"
        if e == "None":
            return None
        if e == "String::new()":
            return ""
        if e == "Vec::new()":
            return []
        m = re.fullmatch(r"Some\((.*)\)", e, re.S)
        if m:
            return self.expr(m.group(1))
        m = re.fullmatch(
            r"(-?\d[\d_]*)(\.\d[\d_]*)?([eE][-+]?\d+)?(?:_?(?:f32|f64|u8|u16|u32|u64|usize|i32|i64))?", e
        )
        if m:
            text = (m.group(1) + (m.group(2) or "") + (m.group(3) or "")).replace("_", "")
            return float(text) if (m.group(2) or m.group(3)) else int(text)
        m = re.fullmatch(r'"((?:[^"\\]|\\.)*)"(?:\.(?:into|to_string|to_owned)\(\))?', e)
        if m:
            return m.group(1)
        m = re.fullmatch(r'String::from\("((?:[^"\\]|\\.)*)"\)', e)
        if m:
            return m.group(1)
        m = re.fullmatch(r"vec!\[(.*)\]", e, re.S)
        if m:
            return [self.expr(x) for x in split_top_level(m.group(1))]
        m = re.fullmatch(r"(?:Self::)?([A-Z][A-Z0-9_]*)", e)
        if m:
            return self.const(m.group(1))
        # a unit enum variant (`DetectMode::VehicleFirst`): serde writes it in snake_case
        m = re.fullmatch(r"(?:\w+::)*[A-Z]\w*::([A-Z][a-z][A-Za-z0-9]*)", e)
        if m:
            return re.sub(r"(?<!^)(?=[A-Z])", "_", m.group(1)).lower()
        return UNKNOWN

    def _literal_fields(self, literal: str) -> dict:
        out = {}
        for item in split_top_level(literal):
            if item.startswith(".."):
                continue
            field, _, expr = item.partition(":")
            out[field.strip()] = self.expr(expr) if expr else UNKNOWN
        return out

    def defaults(self, name: str) -> dict:
        m = re.search(r"impl\s+Default\s+for\s+%s\s*\{" % re.escape(name), self.src)
        if not m:
            raise AssertionError(f"impl Default for {name} not found in {self.path}")
        impl = matching_block(self.src, m.end() - 1)
        for lit in re.finditer(r"\bSelf\s*\{", impl):
            if re.search(r"->\s*$", impl[: lit.start()]):
                continue  # the `fn default() -> Self {` body, not a struct literal
            return self._literal_fields(matching_block(impl, lit.end() - 1))
        raise AssertionError(f"no `Self {{ .. }}` literal in Default for {name}")

    def struct_update(self, impl_of: str, struct: str) -> dict:
        """Fields set by `Struct { a: x, ..Default::default() }` inside `impl Default for impl_of`."""
        m = re.search(r"impl\s+Default\s+for\s+%s\s*\{" % re.escape(impl_of), self.src)
        impl = matching_block(self.src, m.end() - 1) if m else ""
        lit = re.search(r"\b%s\s*\{" % re.escape(struct), impl)
        return self._literal_fields(matching_block(impl, lit.end() - 1)) if lit else {}


# TOML section -> (source file under crates/, struct)
SECTION_STRUCTS = {
    "server": ("anpr-server/src/config.rs", "ServerSection"),
    "auth": ("anpr-server/src/config.rs", "AuthSection"),
    "engine": ("anpr-server/src/config.rs", "EngineSection"),
    "models": ("anpr-server/src/config.rs", "ModelsSection"),
    "detect": ("anpr-server/src/config.rs", "DetectSection"),
    "gate": ("anpr-core/src/gate.rs", "GateConfig"),
    "static_zones": ("anpr-core/src/gate.rs", "StaticZoneConfig"),
    "stream": ("anpr-server/src/config.rs", "StreamSection"),
    "stream.motion": ("anpr-camera/src/motion.rs", "MotionConfig"),
    "stream.tracker": ("anpr-track/src/types.rs", "TrackerConfig"),
    "storage": ("anpr-server/src/config.rs", "StorageSection"),
    "webhooks": ("anpr-store/src/model.rs", "WebhookEndpoint"),
    "cameras": ("anpr-server/src/config.rs", "CameraSpec"),
    "cameras.motion": ("anpr-camera/src/motion.rs", "MotionConfig"),
}

_SOURCES: dict[str, RustSource] = {}


def rust(relpath: str) -> RustSource:
    if relpath not in _SOURCES:
        _SOURCES[relpath] = RustSource(relpath)
    return _SOURCES[relpath]


def struct_for(section: str) -> tuple[RustSource, str]:
    relpath, name = SECTION_STRUCTS[section]
    return rust(relpath), name


def expected_defaults(section: str) -> dict:
    src, name = struct_for(section)
    values = src.defaults(name)
    if section == "stream.tracker":
        # The server overrides some tracker defaults in StreamSection::default.
        values.update(rust("anpr-server/src/config.rs").struct_update("StreamSection", "TrackerConfig"))
    return values


def uncomment_config_lines(text: str) -> str:
    """The config with its commented-out settings (`#key = ...`, `#[[cameras]]`) enabled."""
    pattern = re.compile(r"^#(\[\[?[A-Za-z_.]+\]\]?|[a-z_]+\s*=)")
    return "\n".join(line[1:] if pattern.match(line) else line for line in text.splitlines())


def same_value(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    return a == b


# --------------------------------------------------------------------------- files


class FileFormatTests(unittest.TestCase):
    def test_line_endings_and_encoding(self):
        for path in text_files():
            data = path.read_bytes()
            with self.subTest(path=str(path.relative_to(ROOT))):
                self.assertFalse(data.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM")
                data.decode("utf-8")
                if path.suffix in CRLF_ALLOWED:
                    lines = data.split(b"\n")[:-1]
                    crlf = sum(1 for line in lines if line.endswith(b"\r"))
                    self.assertIn(crlf, (0, len(lines)), "mixed line endings")
                    # Windows PowerShell 5.1 reads BOM-less scripts in the ANSI code page.
                    self.assertTrue(data.isascii(), "non-ASCII character in a Windows file")
                else:
                    self.assertNotIn(b"\r", data, "CR characters (files must use LF line endings)")

    def test_gitattributes_pin_line_endings(self):
        for base in (DEPLOY, DOCS):
            with self.subTest(base=base.name):
                rules = read(base / ".gitattributes")
                self.assertRegex(rules, r"(?m)^\*\s+text=auto\s+eol=lf\s*$")


# --------------------------------------------------------------------------- configs


class ConfigTests(unittest.TestCase):
    def test_configs_parse(self):
        for path in CONFIG_FILES + [DEPLOY / "raspberry-pi" / "Cross.toml"]:
            with self.subTest(path=path.name):
                tomllib.loads(read(path))
                # The commented-out examples must be valid when enabled, too.
                tomllib.loads(uncomment_config_lines(read(path)))

    def _check_keys(self, section: str, table: dict, where: str):
        src, name = struct_for(section)
        fields = set(src.struct_fields(name))
        for key, value in table.items():
            self.assertIn(key, fields, f"{where}: unknown key [{section}] {key} (not a field of {name})")
            nested = f"{section}.{key}"
            if isinstance(value, dict) and nested in SECTION_STRUCTS:
                self._check_keys(nested, value, where)

    def test_config_keys_exist(self):
        for path in CONFIG_FILES:
            doc = tomllib.loads(uncomment_config_lines(read(path)))
            for section, value in doc.items():
                with self.subTest(path=path.name, section=section):
                    self.assertIn(section, SECTION_STRUCTS, f"unknown section [{section}]")
                    for table in value if isinstance(value, list) else [value]:
                        self._check_keys(section, table, path.name)

    def test_example_documents_every_key(self):
        # The example says "copy names from this file": every setting must be in
        # it (commented out is fine).
        doc = tomllib.loads(uncomment_config_lines(read(DEPLOY / "anpr.example.toml")))
        for section in SECTION_STRUCTS:
            table = doc
            for part in section.split("."):
                table = table[0][part] if isinstance(table, list) else table[part]
            entries = table if isinstance(table, list) else [table]
            present = set().union(*(set(entry) for entry in entries))
            src, name = struct_for(section)
            with self.subTest(section=section):
                self.assertEqual(sorted(set(src.struct_fields(name)) - present), [])

    def test_example_shows_the_builtin_defaults(self):
        # Off in the program, so that a settings file from before 1.1.0 still starts; on in the example.
        RECOMMENDED = {("models", "color"), ("models", "person_detector")}
        doc = tomllib.loads(read(DEPLOY / "anpr.example.toml"))
        checked = 0
        for section, table in doc.items():
            self.assertIsInstance(table, dict, f"[{section}] should be a table in the example")
            sections = [(section, table)]
            sections += [(f"{section}.{k}", v) for k, v in table.items() if isinstance(v, dict)]
            for name, values in sections:
                defaults = expected_defaults(name)
                for key, value in values.items():
                    if isinstance(value, dict) or (name, key) in RECOMMENDED:
                        continue
                    with self.subTest(key=f"[{name}] {key}"):
                        self.assertIn(key, defaults, "no default found in the Rust source")
                        expected = defaults[key]
                        self.assertIsNot(expected, UNKNOWN, "default not readable from the Rust source")
                        self.assertIsNotNone(expected, "the default is unset: comment the key out")
                        self.assertTrue(same_value(value, expected), f"example {value!r} != default {expected!r}")
                        checked += 1
        self.assertGreaterEqual(checked, 70)  # the reader really found the defaults

    def test_commented_webhook_defaults(self):
        doc = tomllib.loads(uncomment_config_lines(read(DEPLOY / "anpr.example.toml")))
        defaults = expected_defaults("webhooks")
        first = doc["webhooks"][0]
        for key in ("timeout_ms", "max_attempts"):
            with self.subTest(key=key):
                self.assertTrue(same_value(first[key], defaults[key]))

    def test_installers_render_valid_configs(self):
        bash = find_bash()
        if bash is None:
            self.skipTest("bash not available")
        script = (
            'set -e; . "$1"; out="$(mktemp)"; '
            'render_config "$2" "$out" /var/lib/anpr /opt/anpr "[::]" 8091; cat "$out"; rm -f "$out"'
        )
        for path in CONFIG_FILES[:2]:
            with self.subTest(path=path.name):
                result = subprocess.run(
                    [bash, "-c", script, "render", bash_path(DEPLOY / "linux" / "install-lib.sh"), bash_path(path)],
                    capture_output=True, timeout=300,
                )
                self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
                doc = tomllib.loads(result.stdout.decode("utf-8"))
                self.assertEqual(doc["storage"]["data_dir"], "/var/lib/anpr")
                self.assertEqual(doc["server"]["host"], "[::]")
                self.assertEqual(doc["server"]["port"], 8091)
                for key in ("detector", "vehicle_detector", "ocr", "verifier"):
                    if key in doc["models"]:
                        self.assertTrue(doc["models"][key].startswith("/opt/anpr/models/"), key)


class EnvironmentVariableTests(unittest.TestCase):
    def code_variables(self) -> set[str]:
        config = read(CRATES / "anpr-server" / "src" / "config.rs")
        main = read(CRATES / "anpr-server" / "src" / "main.rs")
        names = set(re.findall(r'\benv\("(ANPR_[A-Z0-9_]+)"\)', config))
        names |= set(re.findall(r'\benv\s*=\s*"(ANPR_[A-Z0-9_]+)"', main))
        self.assertGreater(len(names), 10)
        return names

    def test_example_header_lists_exactly_the_variables_read(self):
        text = read(DEPLOY / "anpr.example.toml")
        header = text[: text.index("\n[server]")]
        self.assertEqual(set(re.findall(r"\bANPR_[A-Z0-9_]+", header)), self.code_variables())

    def test_deployment_table_lists_exactly_the_variables_read(self):
        text = read(DOCS / "DEPLOYMENT.md")
        start = text.index("Environment variables (set them in `anpr.env`")
        table = text[start : text.index("Only the variables listed are read", start)]
        self.assertEqual(set(re.findall(r"\bANPR_[A-Z0-9_]+", table)), self.code_variables())
        for extra in ("NO_COLOR", "ORT_DYLIB_PATH"):
            self.assertIn(extra, table)

    def test_ort_dylib_path_is_read_by_the_engine(self):
        self.assertTrue(any('"ORT_DYLIB_PATH"' in read(p) for p in CRATES.rglob("*.rs")))


# NVIDIA packages in Dockerfile.gpu, compared with pypi.org on 2026-12-28.
NVIDIA_SHA256 = {
    "nvidia-cublas-cu12==12.9.3.13": "d7d51055f161b317c7105ddaae90e71eda059026074ffef93cf7cde2886bfe72",
    "nvidia-cuda-nvrtc-cu12==12.9.86": "210cf05005a447e29214e9ce50851e83fc5f4358df8b453155d5e1918094dcb4",
    "nvidia-cuda-runtime-cu12==12.9.79": "25bba2dfb01d48a9b59ca474a1ac43c6ebf7011f1b0b8cc44f54eb6ac48a96c3",
    "nvidia-cudnn-cu12==9.29.0.40": "d9b9184290e7f9997bcd7ccaef4e992f7f736e0717755bbd6002afac611e97aa",
    "nvidia-curand-cu12==10.3.10.19": "49b274db4780d421bd2ccd362e1415c13887c53c214f0d4b761752b8f9f6aa1e",
}


class OnnxRuntimeChecksumTests(unittest.TestCase):
    def test_every_digest_is_a_known_release_digest(self):
        known = set(ORT_SHA256.values()) | set(NVIDIA_SHA256.values())
        for path in text_files():
            for digest in re.findall(r"\b[0-9a-f]{64}\b", read(path)):
                with self.subTest(path=path.name, digest=digest[:12]):
                    self.assertIn(digest, known)

    def test_setup_sh_table(self):
        text = read(DEPLOY / "raspberry-pi" / "setup.sh")
        body = text[text.index("known_ort_sha256()") :]
        body = body[: body.index("\n}")]
        table = dict(re.findall(r"(\d+\.\d+\.\d+)\) echo ([0-9a-f]{64})", body))
        self.assertEqual(len(table), 3)
        for version, digest in table.items():
            self.assertEqual(digest, ORT_SHA256[("aarch64", version)], version)

    def test_dockerfile_table(self):
        text = read(DEPLOY / "docker" / "Dockerfile")
        rows = re.findall(r"(\d+\.\d+\.\d+)-(x64|aarch64)\)\s+known=([0-9a-f]{64})", text)
        self.assertEqual(len(rows), 6)
        for version, arch, digest in rows:
            self.assertEqual(digest, ORT_SHA256[(arch, version)], f"{arch} {version}")

    def test_docs_name_the_right_archive(self):
        pattern = re.compile(
            r"onnxruntime-linux-(x64(?:-gpu_cuda\d+)?|aarch64)-(\d+\.\d+\.\d+)\.tgz.{0,40}?\b([0-9a-f]{64})\b", re.S
        )
        for path in (DOCS / "DEPLOYMENT.md", DEPLOY / "raspberry-pi" / "README.md"):
            for arch, version, digest in pattern.findall(read(path)):
                with self.subTest(path=path.name, asset=f"{arch}-{version}"):
                    self.assertEqual(digest, ORT_SHA256[(arch, version)])
        readme = read(DEPLOY / "raspberry-pi" / "README.md")
        rows = re.findall(r"\|\s*(\d+\.\d+\.\d+)\s*\|\s*`([0-9a-f]{64})`\s*\|", readme)
        self.assertEqual(len(rows), 3)
        for version, digest in rows:
            self.assertEqual(digest, ORT_SHA256[("aarch64", version)], version)
        manual = re.search(r'V=(\d+\.\d+\.\d+)\n.*?"([0-9a-f]{64})\s+onnxruntime-linux-aarch64-', readme, re.S)
        self.assertIsNotNone(manual)
        self.assertEqual(manual.group(2), ORT_SHA256[("aarch64", manual.group(1))])


# --------------------------------------------------------------------------- proxies, packaging


class ProxyLoggingTests(unittest.TestCase):
    def test_nginx_never_logs_query_strings(self):
        conf = "\n".join(line.split("#", 1)[0] for line in read(DEPLOY / "nginx" / "anpr.conf").splitlines())
        fmt = re.search(r"log_format\s+anpr_noquery\s+(.*?);", conf, re.S)
        self.assertIsNotNone(fmt)
        for var in ("$request ", '$request"', "$request'", "$request_uri", "$args", "$query_string", "$arg_"):
            self.assertNotIn(var, fmt.group(1), var)
        servers = len(re.findall(r"^\s*server\s*\{", conf, re.M))
        access = re.findall(r"^\s*access_log\s+([^;]+);", conf, re.M)
        errors = re.findall(r"^\s*error_log\s+([^;]+);", conf, re.M)
        self.assertEqual(len(access), servers, "every server block needs its own access_log")
        self.assertEqual(len(errors), servers, "every server block needs its own error_log")
        for value in access:
            self.assertIn(value.split()[-1], ("anpr_noquery", "off"), value)
        for value in errors:
            # Below `crit`, nginx writes the full request line (with ?api_key=) into error entries.
            self.assertIn(value.split()[-1], ("crit", "alert", "emerg"), value)

    def test_caddy_filters_every_logger(self):
        text = read(DEPLOY / "caddy" / "Caddyfile")
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        start = code.index("{")
        self.assertEqual(code[:start].strip(), "", "the global options block must come first")
        global_options = matching_block(code, start)
        # The default logger also writes the "http.log.error" entries (with the URI and headers).
        loggers = [global_options] + re.split(r"\n\s*log\s*\{", code)[1:]
        self.assertGreaterEqual(len(loggers), 3)
        for block in loggers:
            with self.subTest(block=block.strip()[:30]):
                self.assertRegex(block, r"request>uri\s+query\s*\{\s*replace\s+api_key\s+REDACTED")
                self.assertRegex(block, r"request>headers>X-Api-Key\s+delete")


class PackagingTests(unittest.TestCase):
    def test_container_can_load_onnx_runtime_dynamically(self):
        text = read(DEPLOY / "docker" / "Dockerfile")
        builder, runtime = text[: text.index("AS runtime")], text[text.index("AS runtime") :]
        self.assertIn("COPY --from=builder /out/ort/ /opt/anpr/lib/", runtime)
        self.assertRegex(runtime, r"ORT_DYLIB_PATH=/opt/anpr/lib/libonnxruntime\.so\b")
        self.assertIn("RUN /usr/local/bin/anpr --version", runtime)
        self.assertIn("sha256sum -c -", builder)
        self.assertIn("--proto '=https'", builder)

    def test_systemd_gpu_drop_in(self):
        unit = read(DEPLOY / "linux" / "anpr.service")
        self.assertRegex(unit, r"(?m)^DevicePolicy=closed$")
        self.assertRegex(unit, r"(?m)^DeviceAllow=\S")
        # With DeviceAllow= entries present, DevicePolicy=auto alone changes nothing:
        # the drop-in has to reset the list.
        self.assertRegex(unit, r"(?m)^#\s+DeviceAllow=\s*$")
        self.assertRegex(unit, r"(?m)^#\s+DevicePolicy=auto\s*$")
        self.assertRegex(read(DOCS / "DEPLOYMENT.md"), r"(?m)^\s*#\s+DeviceAllow=\s*$")

    def test_install_sh_uses_the_tested_helpers(self):
        text = read(DEPLOY / "linux" / "install.sh")
        self.assertRegex(text, r'(?m)^\. "\$SCRIPT_DIR/install-lib\.sh"$')
        helpers = ("toml_get", "env_get", "copy_if_changed", "elf_machine", "install_binary", "render_config", "health_url")
        for helper in helpers:
            self.assertNotRegex(text, r"(?m)^%s\(\)" % helper, f"{helper} must come from install-lib.sh")
        self.assertIn('install_binary "$BINARY" "$PREFIX/bin/anpr"', text)
        self.assertLess(text.index("install_binary "), text.index("systemctl restart"))
        self.assertIn('url="$(health_url ', text)
        self.assertIn("render_config ", text)
        self.assertIn("libonnxruntime_providers_*.so", text)

    def test_compose_copies_the_verifier_threshold(self):
        self.assertIn("/path/to/*.json models/", read(DEPLOY / "docker" / "docker-compose.yml"))


# --------------------------------------------------------------------------- docs/API.md client


def python_blocks(text: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", text, re.S)


class FakeEvents:
    """GET /v1/events as the server implements it: newest first, `before` = seq
    lower than, `next_before` only after a full page, confirmed_only after paging."""

    def __init__(self):
        self.rows: list[dict] = []

    def add(self, first: int, last: int):
        for seq in range(first, last + 1):
            self.rows.append({
                "id": f"evt_{seq:032x}", "seq": seq, "camera_id": "gate1", "ts": f"t{seq}",
                "plate_text": f"KA01AB{seq:04d}",
                "plate_status": "unconfirmed" if seq % 4 == 0 else "confirmed",
                "watchlist_hits": [{"list": "vip"}] if seq % 7 == 0 else [],
            })

    def api(self, method, path, params=None, **_):
        assert (method, path) == ("GET", "/v1/events"), (method, path)
        params = dict(params or {})
        limit = max(1, min(int(params.get("limit", 50)), 500))
        rows = sorted(self.rows, key=lambda r: -r["seq"])
        if params.get("before") is not None:
            rows = [r for r in rows if r["seq"] < int(params["before"])]
        page = rows[:limit]
        next_before = page[-1]["seq"] if len(page) >= limit else None
        if str(params.get("confirmed_only", "")).lower() == "true":
            page = [r for r in page if r["plate_status"] == "confirmed"]
        return {"ok": True, "events": [dict(r) for r in page], "next_before": next_before}

    def confirmed(self, after: int) -> list[int]:
        return sorted(r["seq"] for r in self.rows if r["seq"] > after and r["plate_status"] == "confirmed")


class FakeResponse:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        return None

    def iter_lines(self, decode_unicode=False):
        for line in self.lines:
            yield line() if callable(line) else line


class StopClient(Exception):
    pass


def sse_message(kind: str, data: dict) -> list:
    return [f"event: {kind}", "data: " + json.dumps(data), ""]


class ApiDocsTests(unittest.TestCase):
    def test_python_examples_compile(self):
        for doc in ("API.md", "DEPLOYMENT.md", "CAMERAS.md"):
            for i, block in enumerate(python_blocks(read(DOCS / doc))):
                with self.subTest(doc=doc, block=i):
                    compile(block, f"{doc} python block {i}", "exec")

    def load_sse_client(self) -> dict:
        text = read(DOCS / "API.md")
        m = re.search(r"\*\*Python\*\* \(requests; reconnects and catches up.*?```python\n(.*?)```", text, re.S)
        self.assertIsNotNone(m, "SSE client example not found in API.md")
        try:
            import requests  # noqa: F401  (the example imports it)
        except ImportError:
            stub = types.ModuleType("requests")
            stub.RequestException = type("RequestException", (Exception,), {})
            sys.modules["requests"] = stub
        ns: dict = {"__name__": "api_md_sse_client"}
        exec(compile(m.group(1), "API.md SSE client", "exec"), ns)
        return ns

    def test_catch_up_pages_and_skips_seen_events(self):
        ns = self.load_sse_client()
        store = FakeEvents()
        store.add(1, 1600)
        handled = []
        ns.update(api=store.api, handle=lambda ev: handled.append(ev["seq"]))
        seen = ns["Seen"]()
        last_seq = 1000
        # Received live: everything up to 1000 except 990 and 995, which one
        # camera stored just before 1000 but sent after it (the overlap case).
        for seq in store.confirmed(0):
            if seq <= last_seq and seq not in (990, 995):
                seen.add(f"evt_{seq:032x}")
        newest = ns["catch_up"](last_seq - ns["OVERLAP"], seen, last_seq)
        self.assertEqual(handled, [990, 995] + store.confirmed(last_seq))
        self.assertEqual(newest, 1600)

    def test_seen_is_bounded(self):
        seen = self.load_sse_client()["Seen"](size=3)
        self.assertTrue(all(seen.add(i) for i in range(5)))
        self.assertFalse(seen.add(4))
        self.assertTrue(seen.add(0), "the oldest ids are forgotten")

    def test_follow_loses_and_duplicates_nothing(self):
        ns = self.load_sse_client()
        store = FakeEvents()
        store.add(1, 100)
        handled, connects, sleeps = [], [], []

        def plate(seq):
            # Looked up when the client reads the line, i.e. after the event was stored.
            return ["event: plate", lambda: "data: " + json.dumps(next(r for r in store.rows if r["seq"] == seq)), ""]

        def get(url, params=None, headers=None, stream=False, timeout=None):
            connects.append((url, params))
            if len(connects) == 1:
                store.add(101, 102)                               # stored before the subscription
                return FakeResponse(
                    sse_message("camera", {"camera_id": "gate1", "status": {}})
                    + [lambda: (store.add(103, 105), "")[1]]      # stored after it; two cameras
                    + plate(105)                                  # send 105 before 103 ...
                    + plate(102)                                  # (already caught up: duplicate)
                    + sse_message("lagged", {"skipped": 12})      # ... and 103 is lost here
                    + plate(103)                                  # never read
                )
            store.add(106, 110)                                   # stored while disconnected
            return FakeResponse(plate(110))                       # duplicate of the catch-up

        def sleep(seconds):
            sleeps.append(seconds)
            if len(sleeps) == 2:
                raise StopClient

        ns.update(
            api=store.api,
            handle=lambda ev: handled.append(ev["seq"]),
            session=types.SimpleNamespace(get=get),
            BASE="http://anpr.test",
            time=types.SimpleNamespace(sleep=sleep),
        )
        with self.assertRaises(StopClient):
            ns["follow"]()
        self.assertEqual(len(connects), 2)
        self.assertEqual(connects[0], ("http://anpr.test/v1/events/stream", {"unconfirmed": "false"}))
        self.assertEqual(sorted(handled), store.confirmed(100), "every confirmed event")
        self.assertEqual(len(handled), len(set(handled)), "no event twice")
        self.assertEqual(handled, [101, 102, 105, 103, 106, 107, 109, 110], "caught-up events oldest first")


# --------------------------------------------------------------------------- shell + PowerShell suites


def find_bash() -> str | None:
    if os.name == "nt":
        for candidate in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"):
            if Path(candidate).is_file():
                return candidate
        found = shutil.which("bash")
        # C:\Windows\System32\bash.exe starts WSL, a different machine: not used.
        return found if found and "system32" not in found.lower() else None
    return shutil.which("bash")


def bash_path(path: Path) -> str:
    """The path as bash sees it (Git Bash on Windows: /c/Users/...)."""
    if os.name != "nt":
        return str(path)
    p = path.resolve().as_posix()
    return f"/{p[0].lower()}{p[2:]}" if re.match(r"^[A-Za-z]:/", p) else p


class ShellTests(unittest.TestCase):
    def test_scripts_have_valid_syntax(self):
        bash = find_bash()
        if bash is None:
            self.skipTest("bash not available")
        for script in sorted(DEPLOY.rglob("*.sh")):
            with self.subTest(script=script.name):
                result = subprocess.run([bash, "-n", bash_path(script)], capture_output=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))

    def test_install_lib_suite(self):
        bash = find_bash()
        if bash is None:
            self.skipTest("bash not available")
        result = subprocess.run([bash, bash_path(TESTS / "test_install_lib.sh")], capture_output=True, timeout=900)
        output = (result.stdout + result.stderr).decode(errors="replace")
        self.assertEqual(result.returncode, 0, output)
        self.assertRegex(output, r"\d+ passed, 0 failed")


class WindowsTests(unittest.TestCase):
    def test_windows_installer_suite(self):
        powershell = shutil.which("powershell") if os.name == "nt" else None
        if powershell is None:
            self.skipTest("Windows PowerShell not available")
        result = subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
             "-File", str(TESTS / "Test-WindowsInstall.ps1")],
            capture_output=True, timeout=600,
        )
        output = (result.stdout + result.stderr).decode(errors="replace")
        self.assertEqual(result.returncode, 0, output)
        self.assertRegex(output, r"\d+ passed, 0 failed")


if __name__ == "__main__":
    unittest.main()
