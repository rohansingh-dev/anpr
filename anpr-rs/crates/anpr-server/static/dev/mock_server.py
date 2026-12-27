#!/usr/bin/env python3
"""Development mock of the ANPR HTTP API v1 (anpr-rs/SPEC.md), shaped like anpr-server.

Serves ../index.html plus fixture data for every endpoint the operator console uses, so the
dashboard can be worked on, and tested (see test_dashboard.py), without the Rust server or
models. Response shapes follow crates/anpr-server/src/api.rs and worker.rs, quirks included,
so that the console meets what it will really get:

* JSON envelopes: {"ok": true, "camera": {...}}, {"ok": true, "event": {...}},
  {"ok": true, "from_ms", "to_ms", "stats": {...}}, {"ok": true, "entries": [...]} ...
* SSE: `plate` for confirmed reads, `alert` for EVERY watchlist hit of a confirmed read
  (whitelist hits too), `vehicle` for unconfirmed or plate-less vehicles, `camera` on state
  changes, `lagged`, and `:ping` comments.
* /v1/events sets `next_before` on full pages (MockState.next_before_mode = "always": every non-empty page).
* GET /v1 reports `base_url` as the origin (no /v1, no reverse-proxy prefix).
* /v1/webhooks reports delivery counts under `deliveries`.
* `?api_key=` is read like the server reads it: the raw value, with only %2B and %3D decoded.
* frame.jpg and mjpeg draw boxes unless `annotate=0`; a camera that is not running answers 404.
* Camera ids [A-Za-z0-9._-]{1,64}, fps 0.2-30, PATCH is a JSON merge (null clears an option).
* Hour-of-day statistics are bucketed in UTC.
* Companies, connections and the database (/v1/admin/*, /v1/me) follow SPEC "Companies, live API and admin
  area"; MockState.admin holds their fixtures. A company key sees only its own cameras, events and webhooks
  and gets 403 elsewhere. MockState.admin.legacy = True imitates a server without any of this.

NOT for production: no persistence, no real detection, permissive by design.

    python mock_server.py [--host 127.0.0.1] [--port 8099] [--key devkey] [--no-auth] [--prefix /anpr]
    python mock_server.py --csp-hash      # print sha256 hashes of the inline scripts

Open http://127.0.0.1:8099/ and sign in with the key (default "devkey"), or as a company with
"anpr_acme_key" ("anpr_cityview_key" is switched off, "anpr_north-gate_key" has expired).
Synthetic camera frames, MJPEG and evidence images need numpy + opencv-python; without them
those endpoints answer 404 and the console shows its placeholders. Only the Python standard
library is required otherwise.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import math
import random
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from datetime import datetime, timedelta, timezone
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

try:  # optional: synthetic JPEG frames
    import cv2  # type: ignore
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    cv2 = None
    np = None

INDEX = Path(__file__).resolve().parent.parent / "index.html"
TYPES = ["car", "car", "car", "motorcycle", "motorcycle", "auto_rickshaw", "tempo", "truck", "bus", "bicycle", "tractor"]
COLORS = ["white", "white", "silver", "grey", "black", "red", "blue", "green", "yellow", "orange", "brown", "maroon"]
STATES = ["KA", "MH", "DL", "TN", "KL", "GJ", "UP", "HR", "RJ", "TS"]
DIRECTIONS = ["approaching", "receding", "left_to_right", "right_to_left", "stationary"]
BLACKLISTED = "KA05MN1234"
WHITELISTED = "MH12AB4321"
VERSION = "0.0.0-mock"
START = time.time()
CAMERA_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def now_ms() -> int:
    return int(time.time() * 1000)


def iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_bool(v: str | None) -> bool:
    return (v or "").strip().lower() in ("1", "true", "yes", "on")


def parse_time(v: str | None) -> int | None:
    """Like api.rs parse_time: epoch seconds or ms, or RFC 3339."""
    v = (v or "").strip()
    if not v:
        return None
    if re.fullmatch(r"-?\d+", v):
        n = int(v)
        return n * 1000 if n < 100_000_000_000 else n
    try:
        return int(datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp() * 1000)
    except ValueError:
        return None


def mask_url(url: str) -> str:
    return re.sub(r"//([^:/@]+):[^@]+@", r"//\1:***@", url)


def rand_plate(rng: random.Random) -> str:
    letters = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(rng.choice([1, 2, 2, 3])))
    return f"{rng.choice(STATES)}{rng.randint(1, 99):02d}{letters}{rng.randint(1, 9999):04d}"


def error(status: int, code: str, message: str) -> tuple[int, dict]:
    return status, {"ok": False, "error": {"code": code, "message": message}}


def camera_spec(cid: str, name: str, url: str, *, enabled: bool = True, fps: float | None = 6.0, roi=None) -> dict:
    """CameraSpec as anpr-server stores it (config.rs), every field present."""
    return {"id": cid, "name": name, "url": url, "enabled": enabled, "fps": fps, "width": None, "height": None,
            "rtsp_transport": "tcp", "hwaccel": None, "roi": roi, "motion": None, "require_vehicle": None,
            "min_motion": None, "static_zones": None, "detect_mode": None, "loop_file": False, "realtime": True}


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate_spec(s: dict) -> str | None:
    """serde types + CameraSpec::validate. Returns an error message or None."""
    for k in ("id", "name", "url", "rtsp_transport"):
        if not isinstance(s.get(k), str):
            return f"{k}: invalid type, expected a string"
    for k in ("enabled", "loop_file", "realtime"):
        if not isinstance(s.get(k), bool):
            return f"{k}: invalid type, expected a boolean"
    if not CAMERA_ID.fullmatch(s["id"]):
        return "camera id must be 1-64 chars of A-Z a-z 0-9 - _ ."
    if not s["url"].strip():
        return "camera url is required"
    roi = s.get("roi")
    if roi is not None:
        if not (isinstance(roi, list) and len(roi) == 4 and all(_num(v) for v in roi)):
            return "roi: invalid type, expected an array of 4 numbers"
        if not (all(0.0 <= v <= 1.0 for v in roi) and roi[2] > roi[0] and roi[3] > roi[1]):
            return "roi must be normalised [x1,y1,x2,y2] with x2>x1, y2>y1"
    fps = s.get("fps")
    if fps is not None:
        if not _num(fps):
            return "fps: invalid type, expected a number"
        if not 0.2 <= fps <= 30.0:
            return "fps must be between 0.2 and 30"
    for k in ("width", "height"):
        v = s.get(k)
        if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 0):
            return f"{k}: invalid type, expected an unsigned integer"
    m = s.get("motion")
    if m is not None and not isinstance(m, dict):
        return "motion: invalid type, expected an object"
    mode = s.get("detect_mode")
    if mode is not None and mode not in ("vehicle_first", "full_frame"):
        return f"detect_mode: unknown variant `{mode}`, expected `vehicle_first` or `full_frame`"
    return None


# ---------------------------------------------------------------- companies, connections, database
COMPANY_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,22}")
COMPANY_PATHS = re.compile(r"/v1(/me|/detect(/.*)?|/live.*|/cameras.*|/events.*|/stats|/watchlist.*|/webhooks.*)?|/media/.*")
BACKUP_NAME = re.compile(r"anpr-\d{8}-\d{6}(-[a-z0-9-]+)?\.db")
NARROW = "The number plates are only about 58 pixels wide. Move the camera closer or zoom in until they are at least 90 pixels wide."
DAY_MS = 86400000


def usage(images: int, rng: random.Random) -> dict:
    return {"requests": images + images // 40, "images": images, "plates": int(images * 0.62), "errors": images // rng.randint(90, 160), "busy_ms": images * 52}


class AdminState:
    """Fixtures behind /v1/admin/*, /v1/me and the webhooks of anpr-server (SPEC, "Companies, live API and admin area")."""

    def __init__(self, seed: int = 11) -> None:
        self.rng = random.Random(seed)
        t = now_ms()
        self.legacy = False          # True: a server without /v1/me and /v1/admin
        self.fail: dict[str, tuple[int, dict]] = {}  # path -> error answer (test hook)
        self.me_fails = 0            # how many GET /v1/me are answered with 503 (test hook)
        self.companies: dict[str, dict] = {}
        self.secrets: dict[str, tuple[str, str]] = {}  # api key -> (company id, key id)
        self.last_body: dict | None = None  # JSON of the last admin POST / PATCH
        self.calls: deque[dict] = deque(maxlen=2000)
        self.settings = {"retention_days": 90, "max_evidence_gb": 200.0, "backup_every_hours": 24, "backup_keep": 7}
        self.defaults = {"retention_days": 30, "max_evidence_gb": 50.0, "backup_every_hours": 24, "backup_keep": 7}
        self.problems: list[str] = []
        self.last_check: dict | None = None
        self.reclaimable = 38 * 1024 ** 2
        self.restore_pending: str | None = None
        self.last_restore: dict | None = None
        self.last_cleanup: dict | None = {"ran_at_ms": t - 1500000, "events_deleted": 214, "files_deleted": 856, "bytes_freed": 311427072,
                                          "evidence_bytes": 87 * 1024 ** 3, "errors": 0, "size_cap": {"files_deleted": 0}}
        self.backups = [{"name": f"anpr-{datetime.fromtimestamp((t - i * DAY_MS) / 1000):%Y%m%d}-020000{'-auto' if i != 2 else ''}.db",
                         "bytes": 412 * 1024 ** 2 - i * 5_300_000, "created_ms": t - i * DAY_MS - 3600000, "automatic": i != 2} for i in range(5)]
        self.hooks = [
            {"id": "", "source": "config", "company": None, "url": "https://hooks.example.com/anpr", "events": ["plate", "alert"], "cameras": [], "signed": True,
             "delivered": 128, "failed_attempts": 3, "dead": 1, "consecutive_failures": 0, "last_success_ms": t - 42000, "last_failure_ms": t - 7200000, "last_error": None},
            {"id": "wh_5f21", "source": "api", "company": "acme", "url": "https://vms.acme.example/integrations/anpr/incoming/plates?site=pune-east&version=2", "events": ["plate"],
             "cameras": ["acme.gate-1"], "signed": True, "delivered": 2310, "failed_attempts": 6, "dead": 0, "consecutive_failures": 4, "last_success_ms": t - 900000,
             "last_failure_ms": t - 20000, "last_error": "the server answered 502 Bad Gateway"},
        ]
        for spec, last in (
            ({"id": "acme", "name": "Acme VMS", "contact": "Priya Nair, +91 98450 00000", "images_per_day": 20000, "requests_per_minute": 1200, "max_cameras": 4}, 3000),
            ({"id": "sentinel", "name": "Sentinel Video Systems Private Limited", "contact": "support@sentinel.example"}, 64000),
            ({"id": "cityview", "name": "CityView <b>Traffic</b>", "enabled": False, "images_per_day": 5000}, 5 * DAY_MS),
            ({"id": "north-gate", "name": "Northgate Security", "images_per_day": 1000, "expires_ms": t - 2 * DAY_MS}, 2 * DAY_MS),
        ):
            c = self.add_company(spec, f"anpr_{spec['id']}_key")
            c["created_ms"] = t - 60 * DAY_MS
            c["last_used_ms"] = c["keys"][0]["last_used_ms"] = t - last
            quiet = last // DAY_MS
            c["usage"] = [usage(0 if i < quiet else int((14000 if spec["id"] == "acme" else 2600) * self.rng.uniform(0.5, 1.3)), self.rng) for i in range(30, -1, -1)]
        for i in range(60):
            self.log_call(t - (60 - i) * 1700)

    # ----- companies
    def add_company(self, b: dict, secret: str) -> dict:
        c = {"id": b["id"], "name": b["name"], "contact": b.get("contact") or "", "enabled": b.get("enabled", True), "requests_per_minute": b.get("requests_per_minute") or 0,
             "images_per_day": b.get("images_per_day") or 0, "max_cameras": b.get("max_cameras") or 0, "allow_lan": bool(b.get("allow_lan")), "expires_ms": b.get("expires_ms"),
             "created_ms": now_ms(), "last_used_ms": None, "keys": [], "usage": [usage(0, self.rng) for _ in range(31)]}
        self.companies[c["id"]] = c
        self.add_key(c, "Main", secret)
        return c

    def add_key(self, c: dict, name: str, secret: str) -> dict:
        k = {"id": "key_" + uuid.uuid4().hex[:8], "name": name, "hint": f"anpr_...{secret[-4:]}", "created_ms": now_ms(), "last_used_ms": None}
        c["keys"].append(k)
        self.secrets[secret] = (c["id"], k["id"])
        return k

    @staticmethod
    def company_state(c: dict) -> str:
        return "disabled" if not c["enabled"] else "expired" if c["expires_ms"] and c["expires_ms"] < now_ms() else "active"

    def company_json(self, c: dict, st: "MockState") -> dict:
        out = {k: v for k, v in c.items() if k != "usage"}
        month = c["usage"][-datetime.now().day:]
        out["state"] = self.company_state(c)
        out["today"] = dict(c["usage"][-1])
        out["month"] = {k: sum(u[k] for u in month) for k in ("requests", "images", "plates", "errors", "busy_ms")}
        out["cameras"] = sum(1 for cid in st.cameras if cid.startswith(c["id"] + "."))
        out["live_cameras"] = sum(1 for x in self.live() if x["company"] == c["id"])
        return out

    @staticmethod
    def check(b: dict) -> str | None:
        if "name" in b and not str(b["name"] or "").strip():
            return "name is required"
        for k in ("requests_per_minute", "images_per_day", "max_cameras"):
            if k in b and (not isinstance(b[k], int) or isinstance(b[k], bool) or b[k] < 0):
                return f"{k}: expected a whole number, 0 or more"
        return None

    # ----- connections
    def live(self) -> list[dict]:
        t, r = now_ms(), random.Random(now_ms() // 3000)
        if self.companies.get("acme") is None:
            return []
        rows = [("acme.gate-1", "acme", 1920, 1080, 112, None), ("acme.basement-ramp-north", "acme", 1280, 720, 58, NARROW)]
        if "sentinel" in self.companies:
            rows.append(("sentinel.toll-3", "sentinel", 2560, 1440, None, None))
        return [{"camera_id": cid, "company": co, "frames": 8000 + t // 200 % 100000, "analysed": 5200, "events": 96, "fps": round(r.uniform(4.2, 6.4), 1), "width": w, "height": h,
                 "first_ms": t - 5400000, "last_ms": t - r.randint(60, 400), "avg_ms": round(r.uniform(41, 64), 1), "vehicles_now": r.randint(0, 4), "plate_width_px": pw, "advice": adv}
                for cid, co, w, h, pw, adv in rows]

    def connections(self) -> dict:
        t, r = now_ms(), random.Random(now_ms() // 1000)

        def client(company, name, key, ip, agent, last_minute, errors, last_error, ago, streams=0) -> dict:
            return {"company": company, "company_name": name, "key": key, "ip": ip, "agent": agent, "first_seen_ms": t - 5400000, "last_seen_ms": t - ago,
                    "requests": last_minute * 80 + errors, "last_minute": last_minute, "errors": errors, "last_error": last_error, "open_streams": streams}
        clients = [client("acme", "Acme VMS", "Main", "203.0.113.24", "AcmeRecorder/7.4 (Windows Server 2022; x64) libcurl/8.9", 600 + r.randint(0, 60), 14, "invalid_image", 300, 1),
                   client("sentinel", "Sentinel Video Systems Private Limited", "Site Pune", "2001:db8:85a3:0:0:8a2e:370:7334", "python-requests/2.32.3", 290 + r.randint(0, 20), 0, None, 900),
                   client(None, None, "config", "127.0.0.1", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", 40, 0, None, 100, 1),
                   client(None, None, None, "198.51.100.77", "curl/8.4.0", 6, 31, "unauthorized", 21000),
                   client("cityview", "CityView <b>Traffic</b>", "Main", "192.0.2.10", "", 2, 118, "company_disabled", 48000)]
        return {"ok": True, "now_ms": t, "clients": [c for c in clients if c["company"] is None or c["company"] in self.companies], "live": self.live(), "webhooks": list(self.hooks),
                "load": {"running": r.randint(1, 4), "waiting": r.randint(0, 3), "max_parallel": 4, "max_queue": 64, "rejected": 2, "avg_ms": round(r.uniform(46, 61), 1)}}

    def log_call(self, ts: int) -> None:
        r = self.rng
        roll = r.random()
        call = {"ts_ms": ts, "company": "acme", "key": "Main", "ip": "203.0.113.24", "method": "POST", "path": "/v1/live", "status": 200, "ms": r.randint(38, 90),
                "bytes_in": r.randint(90_000, 420_000), "images": 1, "plates": r.randint(0, 2), "error": None}
        if roll < 0.06:
            call.update(company=None, key=None, ip="198.51.100.77", path="/v1/detect", status=401, ms=1, images=0, plates=0, error="unauthorized")
        elif roll < 0.12:
            call.update(status=422, ms=4, images=0, plates=0, error="invalid_image")
        elif roll < 0.14:
            call.update(status=503, ms=2, images=0, plates=0, error="busy")
        elif roll < 0.4:
            call.update(company="sentinel", key="Site Pune", ip="2001:db8:85a3:0:0:8a2e:370:7334", path="/v1/detect")
        elif roll < 0.5:
            call.update(company=None, key="config", ip="127.0.0.1", method="GET", path="/v1/cameras/basement-ramp-north-west/frame.jpg", bytes_in=0, images=0, plates=0, ms=3)
        self.calls.append(call)

    def tick(self) -> None:
        for _ in range(3):
            self.log_call(now_ms())
        for cid, n in (("acme", 14), ("sentinel", 5)):
            c = self.companies.get(cid)
            if c and self.company_state(c) == "active":
                u = c["usage"][-1]
                u["images"] += n; u["requests"] += n; u["plates"] += n * 6 // 10
                c["last_used_ms"] = now_ms()

    # ----- database
    def database(self, st: "MockState") -> dict:
        evs = st.events
        tables = {"events": 184_000 + len(evs), "watchlist": len(st.watch), "cameras": len(st.cameras), "companies": len(self.companies),
                  "api_keys": sum(len(c["keys"]) for c in self.companies.values()), "company_usage": 31 * len(self.companies), "webhooks": 1,
                  "webhook_outbox": st.deliveries["pending"], "settings": 4}
        return {"engine": "SQLite 3.46.0", "path": "C:\\ProgramData\\anpr\\data\\anpr.db", "schema_version": 4, "journal_mode": "wal", "write_connections": 1, "read_connections": 4,
                "read_busy": random.randint(0, 2), "size_bytes": 412 * 1024 ** 2 + self.reclaimable, "wal_bytes": 3_400_000 + random.randint(0, 900_000), "reclaimable_bytes": self.reclaimable,
                "tables": [{"name": k, "rows": v} for k, v in tables.items()], "first_event_ms": evs[0]["ts_ms"] if evs else None, "last_event_ms": evs[-1]["ts_ms"] if evs else None,
                "pictures_path": "C:\\ProgramData\\anpr\\data\\evidence", "backup_path": "C:\\ProgramData\\anpr\\data\\backups", "retention_days": self.settings["retention_days"],
                "max_evidence_gb": self.settings["max_evidence_gb"], "last_cleanup": self.last_cleanup, "restore_pending": self.restore_pending, "last_restore": self.last_restore}

    def handle(self, st: "MockState", base: str, method: str, path: str, one, body: dict) -> tuple[int, dict]:
        """One /v1/admin/* call (the caller holds the lock). `base` is the service origin."""
        if path in self.fail:
            return self.fail[path]
        if method in ("POST", "PATCH"):
            self.last_body = dict(body)
        urls = {"base_url": base, "docs_url": base + "/docs"}
        missing = error(404, "not_found", "not found")
        if path == "/companies" and method == "GET":
            return 200, {"ok": True, "companies": [self.company_json(c, st) for c in self.companies.values()]}
        if path == "/companies" and method == "POST":
            problem = "name is required" if not body.get("name") else self.check(body)
            cid = body.get("id") or re.sub(r"[^a-z0-9]+", "-", str(body.get("name")).lower()).strip("-")[:23]
            if problem or not COMPANY_ID.fullmatch(cid) or cid in ("admin", "api", "upload", "test"):
                return error(422, "invalid", problem or "id: use 1 to 23 small letters, digits and hyphens")
            if cid in self.companies or any(x.lower().startswith(cid + ".") for x in list(st.cameras) + [e["camera_id"] for e in st.events]):
                return error(409, "conflict", f"the id '{cid}' is in use, or cameras or events with it still exist")
            secret = "anpr_" + uuid.uuid4().hex + uuid.uuid4().hex[:11]
            c = self.add_company({**body, "id": cid}, secret)
            return 201, {"ok": True, "company": self.company_json(c, st), "key": c["keys"][0], "api_key": secret, **urls}
        m = re.fullmatch(r"/companies/([^/]+)(?:/keys(?:/([^/]+))?)?", path)
        if m:
            c = self.companies.get(m.group(1))
            if c is None:
                return missing
            if path.endswith("/keys") and method == "POST":
                secret = "anpr_" + uuid.uuid4().hex + uuid.uuid4().hex[:11]
                return 201, {"ok": True, "key": self.add_key(c, body.get("name") or "Key", secret), "api_key": secret, **urls}
            if m.group(2) and method == "DELETE":
                if not any(k["id"] == m.group(2) for k in c["keys"]):
                    return missing
                c["keys"] = [k for k in c["keys"] if k["id"] != m.group(2)]
                self.secrets = {s: v for s, v in self.secrets.items() if v[1] != m.group(2)}
                return 200, {"ok": True}
            if method == "GET":
                today = datetime.now().date()
                days = [{"day": str(today - timedelta(days=30 - i)), **u} for i, u in enumerate(c["usage"])]
                return 200, {"ok": True, "company": self.company_json(c, st), "usage": days, **urls}
            if method == "PATCH":
                if self.check(body):
                    return error(422, "invalid", self.check(body))
                c.update({k: v for k, v in body.items() if k in c and k not in ("id", "keys", "usage")})
                return 200, {"ok": True, "company": self.company_json(c, st)}
            if method == "DELETE":
                del self.companies[c["id"]]
                self.secrets = {s: v for s, v in self.secrets.items() if v[0] != c["id"]}
                self.hooks = [w for w in self.hooks if w["company"] != c["id"]]
                gone = 0
                if one("data") == "delete":
                    keep = [e for e in st.events if not e["camera_id"].startswith(c["id"] + ".")]
                    gone, st.events = len(st.events) - len(keep), keep
                return 200, {"ok": True, "events_deleted": gone, "files_deleted": gone * 4}
        if path == "/connections" and method == "GET":
            return 200, self.connections()
        if path == "/requests" and method == "GET":
            rows = [c for c in reversed(self.calls) if (not one("company") or c["company"] == one("company")) and (not parse_bool(one("errors")) or c["status"] >= 400)]
            return 200, {"ok": True, "requests": rows[:int(one("limit") or 200)]}
        if path == "/database" and method == "GET":
            return 200, {"ok": True, "database": self.database(st), "disk": {"free_bytes": 121 * 1024 ** 3, "total_bytes": 476 * 1024 ** 3}, "settings": dict(self.settings), "last_check": self.last_check}
        if path == "/database/check" and method == "POST":
            self.last_check = {"ok": not self.problems, "problems": list(self.problems), "ts_ms": now_ms()}
            return 200, {"ok": True, "healthy": not self.problems, "problems": list(self.problems)}
        if path == "/database/optimize" and method == "POST":
            size, self.reclaimable = 412 * 1024 ** 2, 0
            return 200, {"ok": True, "bytes_before": size + 38 * 1024 ** 2, "bytes_after": size, "duration_ms": 840}
        if path == "/database/cleanup" and method == "POST":
            days = body.get("older_than_days")
            limit = days if days is not None else self.settings["retention_days"]
            keep = [e for e in st.events if not limit or e["ts_ms"] >= now_ms() - limit * DAY_MS]
            gone, st.events = len(st.events) - len(keep), keep
            self.last_cleanup = {"ran_at_ms": now_ms(), "events_deleted": gone, "files_deleted": gone * 4, "bytes_freed": gone * 700_000, "evidence_bytes": 86 * 1024 ** 3, "errors": 0,
                                 "size_cap": {"files_deleted": 0}}
            return 200, {"ok": True, "report": self.last_cleanup}
        if path == "/database/backups" and method == "GET":
            return 200, {"ok": True, "backups": list(self.backups)}
        if path == "/database/backups" and method == "POST":
            b = {"name": f"anpr-{datetime.now():%Y%m%d-%H%M%S}.db", "bytes": 412 * 1024 ** 2, "created_ms": now_ms(), "automatic": False}
            self.backups.insert(0, b)
            return 201, {"ok": True, "backup": b}
        m = re.fullmatch(r"/database/backups/([^/]+)(/restore)?", path)
        if m:
            if not any(b["name"] == m.group(1) for b in self.backups):
                return missing
            if m.group(2) and method == "POST":
                self.restore_pending = m.group(1)
                return 200, {"ok": True, "restart_needed": True}
            if not m.group(2) and method == "DELETE":
                self.backups = [b for b in self.backups if b["name"] != m.group(1)]
                return 200, {"ok": True}
        if path == "/database/restore" and method == "DELETE":
            self.restore_pending = None
            return 200, {"ok": True}
        if path == "/settings" and method in ("GET", "PATCH"):
            self.settings.update({k: v for k, v in body.items() if k in self.settings})
            return 200, {"ok": True, "settings": dict(self.settings), "defaults": dict(self.defaults)}
        return error(404, "not_found", f"no route for {method} /v1/admin{path}")

    def handle_hooks(self, st: "MockState", owner: str | None, method: str, path: str, body: dict) -> tuple[int, dict]:
        """/v1/webhooks* for the admin (owner None: sees all) or one company."""
        if path == "/v1/webhooks" and method == "GET":
            out = {"ok": True, "endpoints": [w for w in self.hooks if owner is None or w["company"] == owner]}
            return 200, out if owner else {**out, "deliveries": dict(st.deliveries)}
        if path == "/v1/webhooks" and method == "POST":
            self.last_body = dict(body)
            if "loopback" in str(body.get("url")):
                return error(422, "invalid", "this address is not allowed")
            w = {"id": "wh_" + uuid.uuid4().hex[:6], "source": "api", "company": owner, "url": body.get("url"), "events": body.get("events") or [], "cameras": body.get("cameras") or [],
                 "signed": True, "delivered": 0, "failed_attempts": 0, "dead": 0, "consecutive_failures": 0, "last_success_ms": None, "last_failure_ms": None, "last_error": None}
            self.hooks.append(w)
            return 201, {"ok": True, "endpoint": w, "secret": body.get("secret") or uuid.uuid4().hex + uuid.uuid4().hex}
        if path == "/v1/webhooks/test" and method == "POST":
            st.deliveries["pending"] += 1
            return 200, {"ok": True, "queued": 1}
        m = re.fullmatch(r"/v1/webhooks/([^/]+?)(/test)?", path)
        w = next((x for x in self.hooks if m and x["id"] == m.group(1) and (owner is None or x["company"] == owner)), None)
        if w and m.group(2) and method == "POST":
            w.update(delivered=w["delivered"] + 1, last_success_ms=now_ms(), consecutive_failures=0)
            return 200, {"ok": True, "queued": 1}
        if w and not m.group(2) and method == "DELETE":
            self.hooks.remove(w)
            return 200, {"ok": True}
        return error(404, "not_found", "webhook not found")


class MockState:
    """In-memory fixtures shared by request threads and the generator thread, plus test hooks."""

    def __init__(self, seed: int = 7, history: int = 420) -> None:
        self.lock = threading.Condition()
        self.rng = random.Random(seed)
        self.seq = 0
        self.events: list[dict] = []  # oldest first
        self.stream: list[tuple[int, str, str, dict]] = []  # (index, kind, camera_id, payload)
        self.stream_index = 0
        self.media: OrderedDict[str, bytes] = OrderedDict()
        self.deliveries = {"pending": 0, "delivered": 128, "dead": 1}
        self.admin = AdminState()
        self.closing = False
        # ---- test hooks (see test_dashboard.py)
        self.detect_delay = 0.4
        self.snapshot_delay = 0.6
        self.sse_ping_s = 15.0
        self.active = {"sse": 0, "mjpeg": 0}  # long-lived responses currently open
        self.requests: deque[dict] = deque(maxlen=5000)
        self.last_patch: dict | None = None
        self.last_create: dict | None = None
        self.stats_override: dict | None = None  # replaces the whole /v1/stats answer
        self.next_before_mode = "full"  # "full" (api.rs today) or "always" (every non-empty page)
        t = now_ms()
        self.cameras: dict[str, dict] = {}
        for spec, cam_state in (
            (camera_spec("gate1", "Main gate", "rtsp://admin:secret@192.168.1.20:554/Streaming/Channels/101", roi=[0.0, 0.25, 1.0, 1.0]), "streaming"),
            (camera_spec("gate2", "Exit gate", "rtsp://admin:secret@192.168.1.21:554/Streaming/Channels/101"), "backoff"),
            (camera_spec("parking", "Basement parking <b>B2</b>", "rtsp://viewer:pw@192.168.1.30/stream1"), "streaming"),
            (camera_spec("lobby", "Visitor lobby", "v4l2:///dev/video0", enabled=False), None),
        ):
            self.cameras[spec["id"]] = {"spec": spec, "state": cam_state, "frames": 123456, "created_ms": t - 86400000 * 20}
        self.watch: list[dict] = [
            {"id": 1, "plate": BLACKLISTED, "list": "blacklist", "label": "Stolen vehicle FIR 112/2026", "notes": "Inform control room", "fuzzy": True, "created_ms": t - 86400000 * 3, "expires_ms": None},
            {"id": 2, "plate": WHITELISTED, "list": "whitelist", "label": "Staff: R. Iyer", "notes": None, "fuzzy": False, "created_ms": t - 86400000 * 10, "expires_ms": None},
            {"id": 3, "plate": "DL3CAF0042", "list": "vip", "label": "<img src=x onerror=alert('xss')>", "notes": "Escaping test", "fuzzy": True, "created_ms": t - 86400000, "expires_ms": t + 86400000 * 30},
            {"id": 4, "plate": "TN09BC7777", "list": "blacklist", "label": "Expired entry", "notes": None, "fuzzy": True, "created_ms": t - 86400000 * 60, "expires_ms": t - 86400000},
        ]
        self.watch_next = 5
        for _ in range(history):
            ts = t - self.rng.randint(0, 3 * 86400 * 1000)
            self.add_event(self.rng.choice(["gate1", "gate1", "parking", "gate2"]), ts=ts, publish=False)
        self.events.sort(key=lambda e: e["ts_ms"])
        for i, ev in enumerate(self.events, 1):
            ev["seq"] = i
        self.seq = len(self.events)

    def add_company_data(self, events: int = 25) -> None:
        """One camera and some events that belong to the company "acme"."""
        with self.lock:
            self.cameras["acme.yard"] = {"spec": camera_spec("acme.yard", "Acme yard", "rtsp://198.51.100.9/live"), "state": "streaming", "frames": 900, "created_ms": now_ms()}
        for i in range(events):
            self.add_event("acme.gate-1", ts=now_ms() - (events - i) * 60000, publish=False)

    # ------------------------------------------------------------- cameras
    @staticmethod
    def status(state: str | None, frames: int = 0) -> dict | None:
        """CameraStatus of a running worker; None when the camera is not running (as api.rs reports it)."""
        if state is None:
            return None
        st: dict = {"state": state}
        if state == "backoff":
            st["retry_in_ms"] = 8000
        if state == "failed":
            st["error"] = "connection refused"
        streaming = state == "streaming"
        return {"state": st, "fps_in": 5.8 if streaming else 0.0, "frames_total": frames if streaming else 0,
                "frames_dropped": 12 if streaming else 0, "reconnects": 2,
                "last_frame_ms": now_ms() - 150 if streaming else None,
                "last_error": "rtsp: 401 Unauthorized" if state == "backoff" else None,
                "width": 1920 if streaming else 0, "height": 1080 if streaming else 0}

    def camera_json(self, c: dict) -> dict:
        """api.rs camera_json: the spec with the URL masked, plus worker status."""
        spec = c["spec"]
        out = dict(spec)
        out["url"] = out["url_masked"] = mask_url(spec["url"])
        running = c["state"] is not None
        out["company"] = next((c for c in getattr(self, "companies", {}) if spec["id"].startswith(c + ".")), None)
        out["running"] = running
        out["paused"] = c.get("paused") if running else None
        out["status"] = self.status(c["state"], c["frames"])
        out["stats"] = {"frames": c["frames"], "analysed": c["frames"] // 3, "events": 42, "confirmed": 37, "unconfirmed": 5,
                        "rejected_candidates": 3, "last_event_ms": now_ms() - 60000, "avg_analyse_ms": 48.5} if running else None
        out["frame_url"] = f"/v1/cameras/{spec['id']}/frame.jpg"
        out["mjpeg_url"] = f"/v1/cameras/{spec['id']}/mjpeg"
        return out

    def set_camera_state(self, cid: str, state: str | None, publish: bool = True) -> None:
        with self.lock:
            c = self.cameras[cid]
            c["state"] = state
            if publish and state is not None:
                self.push("camera", cid, {"camera_id": cid, "status": self.status(state, c["frames"])})

    # ------------------------------------------------------------- events
    def hits(self, plate: str | None) -> list[dict]:
        if not plate:
            return []
        out = []
        for w in self.watch:
            if w.get("expires_ms") and w["expires_ms"] < now_ms():
                continue
            if w["plate"] == plate:
                out.append({"entry_id": w["id"], "list": w["list"], "plate": w["plate"], "label": w.get("label"), "distance": 0.0})
            elif w.get("fuzzy") and len(w["plate"]) == len(plate) and sum(a != b for a, b in zip(w["plate"], plate)) == 1:
                out.append({"entry_id": w["id"], "list": w["list"], "plate": w["plate"], "label": w.get("label"), "distance": 0.3})
        return out

    def add_event(self, cam: str, plate: str | None = "", status: str | None = None, ts: int | None = None,
                  publish: bool = True) -> dict:
        """Create, store and (like worker.rs emit) publish one vehicle event.

        plate "" picks a random plate (or none); status None picks one: "confirmed" for most plates,
        sometimes "unconfirmed"; plate-less vehicles are always "none".
        """
        rng = self.rng
        ts = now_ms() if ts is None else ts
        valid = True
        if plate == "":
            roll = rng.random()
            if roll < 0.08:
                plate = None
            elif roll < 0.16:
                plate = rand_plate(rng)[:-1] + "O"
                valid = False
            else:
                plate = rand_plate(rng)
        if plate is None:
            status = "none"
        elif status is None:
            status = "unconfirmed" if rng.random() < 0.06 else "confirmed"
        eid = "evt_" + uuid.uuid4().hex
        day = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y%m%d")
        base = f"{cam}/{day}/{eid}"
        conf = round(rng.uniform(0.62, 0.995), 3)
        reads = rng.randint(2, 4)
        ev = {
            "id": eid, "seq": 0, "camera_id": cam, "source": "live", "ts_ms": ts, "ts": iso(ts),
            "plate_text": plate, "plate_raw": plate, "plate_conf": conf if plate else None, "plate_valid": bool(plate) and valid,
            "plate_format": "standard" if plate and valid else None, "state_code": plate[:2] if plate and valid else None,
            "vehicle_type": rng.choice(TYPES), "vehicle_type_conf": round(rng.uniform(0.55, 0.98), 3),
            "vehicle_color": rng.choice(COLORS), "vehicle_color_conf": round(rng.uniform(0.4, 0.9), 3),
            "direction": rng.choice(DIRECTIONS), "votes": reads if status == "confirmed" else 1, "reads": reads,
            "vehicle_bbox": [420.0, 380.0, 1180.0, 960.0], "plate_bbox": [700.0, 840.0, 880.0, 890.0] if plate else None,
            "image_w": 1920, "image_h": 1080,
            "full_image": base + "_full.jpg", "annotated_image": base + "_annotated.jpg",
            "plate_image": base + "_plate.jpg" if plate else None, "vehicle_image": base + "_vehicle.jpg",
            "watchlist_hits": [],
            "extra": {"plate_status": status, "accepted_reads": reads if status == "confirmed" else 0, "verifier": None,
                      "linked_vehicle": True, "plate_moved": True, "track_id": rng.randint(1, 9999),
                      "first_seen_ms": ts - 1800, "last_seen_ms": ts + 400, "emit_reason": "track_ended",
                      "state_name": None, "plate_reads": []},
        }
        # state.rs event_json: media URLs (root-relative) + the confirmation verdict flattened
        for k in ("full", "annotated", "plate", "vehicle"):
            rel = ev[k + "_image"]
            ev[k + "_image_url"] = "/media/" + rel if rel else None
        ev["plate_status"] = status
        with self.lock:
            ev["watchlist_hits"] = self.hits(plate)  # Store::insert_event checks every plate
            self.seq += 1
            ev["seq"] = self.seq
            self.events.append(ev)
            if publish:
                if status == "confirmed":
                    self.push("plate", cam, ev)
                    if ev["watchlist_hits"]:
                        self.push("alert", cam, ev)
                else:
                    self.push("vehicle", cam, ev)
        return ev

    def push(self, kind: str, cam: str, payload: dict) -> None:
        """Put a message on the SSE bus (caller holds or may take the lock)."""
        with self.lock:
            self.stream_index += 1
            self.stream.append((self.stream_index, kind, cam, payload))
            if len(self.stream) > 500:
                del self.stream[:-500]
            self.lock.notify_all()

    def tick(self) -> None:
        with self.lock:
            live = [c for c in self.cameras.values() if c["state"] == "streaming"]
            for c in live:
                c["frames"] += self.rng.randint(20, 40)
            cam = self.rng.choice(live)["spec"]["id"] if live else None
            flip = self.rng.random() < 0.08 and "gate2" in self.cameras
            self.admin.tick()
        if cam:
            self.add_event(cam, BLACKLISTED if self.rng.random() < 0.12 else "")
        if flip:
            cur = self.cameras["gate2"]["state"]
            if cur is not None:
                self.set_camera_state("gate2", {"backoff": "connecting", "connecting": "streaming", "streaming": "backoff"}.get(cur, "backoff"))

    def remember_media(self, path: str, data: bytes) -> None:
        with self.lock:
            self.media[path] = data
            while len(self.media) > 60:
                self.media.popitem(last=False)

    def stats(self, frm: int, to: int) -> dict:
        with self.lock:
            evs = [e for e in self.events if frm <= e["ts_ms"] <= to]
        by_type: dict[str, int] = {}
        by_cam: dict[str, int] = {}
        for e in evs:
            by_type[e["vehicle_type"]] = by_type.get(e["vehicle_type"], 0) + 1
            by_cam[e["camera_id"]] = by_cam.get(e["camera_id"], 0) + 1
        if to - frm <= 86400000 + 60000:  # hour of day (UTC) for one day
            hours = [0] * 24
            for e in evs:
                hours[datetime.fromtimestamp(e["ts_ms"] / 1000, tz=timezone.utc).hour] += 1
            by_hour: list[dict] = [{"hour": i, "count": n} for i, n in enumerate(hours)]
        else:  # hourly time buckets for longer ranges
            buckets: dict[int, int] = {}
            for e in evs:
                b = e["ts_ms"] // 3600000 * 3600000
                buckets[b] = buckets.get(b, 0) + 1
            by_hour = [{"ts_ms": k, "count": v} for k, v in sorted(buckets.items())]
        plates = [e for e in evs if e.get("plate_text")]
        return {"totals": {"events": len(evs), "plates": len(plates), "valid": sum(1 for e in evs if e["plate_valid"]),
                           "alerts": sum(1 for e in evs if e["watchlist_hits"] and e["plate_status"] == "confirmed"),
                           "unique_plates": len({e["plate_text"] for e in plates})},
                "by_type": by_type, "by_camera": by_cam, "by_hour": by_hour,
                "read_rate": round(len(plates) / len(evs), 4) if evs else 0.0}


# ---------------------------------------------------------------- images
def synth_frame(w: int = 960, h: int = 540, plate: str = BLACKLISTED, annotate: bool = False, kind: str = "full", t: float | None = None) -> bytes | None:
    if cv2 is None or np is None:
        return None
    t = time.time() if t is None else t
    img = np.full((h, w, 3), (38, 40, 44), np.uint8)
    cv2.rectangle(img, (0, int(h * 0.45)), (w, h), (72, 72, 74), -1)
    off = int(t * 90) % 140
    for x in range(-140 + off, w, 140):
        cv2.rectangle(img, (x, int(h * 0.70)), (x + 70, int(h * 0.715)), (215, 215, 215), -1)
    cx = int((math.sin(t / 2.5) * 0.28 + 0.5) * w)
    car = (cx - int(w * 0.16), int(h * 0.40), cx + int(w * 0.16), int(h * 0.90))
    cv2.rectangle(img, car[:2], car[2:], (52, 52, 190), -1)
    cv2.rectangle(img, (car[0] + 30, car[1] + 20), (car[2] - 30, car[1] + int(h * 0.16)), (90, 70, 60), -1)
    pw, ph = int(w * 0.13), int(h * 0.055)
    pl = (cx - pw // 2, int(h * 0.78), cx + pw // 2, int(h * 0.78) + ph)
    cv2.rectangle(img, pl[:2], pl[2:], (245, 245, 245), -1)
    cv2.rectangle(img, pl[:2], (pl[0] + 10, pl[3]), (166, 71, 23), -1)
    fs = min(ph / 40.0, (pw - 22) / (max(1, len(plate)) * 20.0))  # keep the text inside the plate
    cv2.putText(img, plate, (pl[0] + 14, pl[3] - int(ph * 0.22)), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), max(1, int(fs * 2)), cv2.LINE_AA)
    cv2.putText(img, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 230), 2, cv2.LINE_AA)
    if annotate:
        cv2.rectangle(img, car[:2], car[2:], (255, 170, 0), 3)
        cv2.putText(img, "CAR", (car[0], car[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 170, 0), 2, cv2.LINE_AA)
        cv2.rectangle(img, pl[:2], pl[2:], (0, 220, 0), 3)
        cv2.putText(img, plate, (pl[0], pl[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2, cv2.LINE_AA)
    if kind == "plate":
        img = img[pl[1]:pl[3], pl[0]:pl[2]]
    elif kind == "vehicle":
        img = img[car[1]:car[3], car[0]:car[2]]
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 78])
    return buf.tobytes() if ok else None


def annotate_upload(data: bytes, scene: dict) -> bytes | None:
    if cv2 is None or np is None:
        return None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    for v in scene["vehicles"]:
        b = v.get("vehicle_bbox")
        if b:
            cv2.rectangle(img, (b["x1"], b["y1"]), (b["x2"], b["y2"]), (255, 170, 0), 3)
        for p in v["plates"]:
            b = p["plate_bbox"]
            cv2.rectangle(img, (b["x1"], b["y1"]), (b["x2"], b["y2"]), (0, 220, 0), 3)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


def box(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> dict:
    x1, y1, x2, y2 = (int(round(v)) for v in (x1, y1, x2, y2))
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "width": x2 - x1, "height": y2 - y1, "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2,
            "x1_norm": round(x1 / w, 4), "y1_norm": round(y1 / h, 4), "x2_norm": round(x2 / w, 4), "y2_norm": round(y2 / h, 4)}


def make_scene(w: int, h: int, ocr: bool = True) -> dict:
    v1 = box(w * 0.08, h * 0.35, w * 0.46, h * 0.92, w, h)
    v2 = box(w * 0.58, h * 0.42, w * 0.80, h * 0.86, w, h)
    p1 = {"plate_conf": 0.91, "plate_bbox": box(w * 0.20, h * 0.78, w * 0.32, h * 0.84, w, h), "plate_text": BLACKLISTED if ocr else None,
          "plate_text_raw": BLACKLISTED if ocr else None, "ocr_conf": 0.97 if ocr else None, "valid_format": ocr, "read_status": "read" if ocr else "ocr_disabled",
          "vehicle_index": 1, "plate_format": "standard", "state_code": "KA", "state_name": "Karnataka"}
    p2 = {"plate_conf": 0.66, "plate_bbox": box(w * 0.66, h * 0.76, w * 0.73, h * 0.80, w, h), "plate_text": "MH12A8432" if ocr else None,
          "plate_text_raw": "MH12A8432" if ocr else None, "ocr_conf": 0.41 if ocr else None, "valid_format": False, "read_status": "uncertain" if ocr else "ocr_disabled",
          "vehicle_index": 2, "plate_format": "unknown", "state_code": None, "state_name": None}
    p3 = {"plate_conf": 0.55, "plate_bbox": box(w * 0.88, h * 0.70, w * 0.95, h * 0.74, w, h), "plate_text": None, "plate_text_raw": None, "ocr_conf": None,
          "valid_format": False, "read_status": "unreadable", "vehicle_index": 3, "plate_format": None, "state_code": None, "state_name": None}
    vehicles = [
        {"vehicle_index": 1, "vehicle_id": "veh_1", "vehicle_type": "car", "vehicle_type_source": "detector", "vehicle_type_conf": 0.93, "vehicle_conf": 0.9,
         "vehicle_color": {"name": "red", "hex": "#B3302C", "share": 0.62}, "vehicle_color_name": "red", "vehicle_bbox": v1, "plate": p1, "plates": [p1]},
        {"vehicle_index": 2, "vehicle_id": "veh_2", "vehicle_type": "auto_rickshaw", "vehicle_type_source": "detector", "vehicle_type_conf": 0.81, "vehicle_conf": 0.84,
         "vehicle_color": {"name": "yellow", "hex": "#D8B21A", "share": 0.48}, "vehicle_color_name": "yellow", "vehicle_bbox": v2, "plate": p2, "plates": [p2]},
        {"vehicle_index": 3, "vehicle_id": "veh_3", "vehicle_type": "unknown", "vehicle_type_source": "plate_only", "vehicle_type_conf": None, "vehicle_conf": None,
         "vehicle_color": {"name": "unknown", "hex": None, "share": 0.0}, "vehicle_color_name": "unknown", "vehicle_bbox": None, "plate": p3, "plates": [p3]},
    ]
    return {"schema_version": 1, "timestamp": iso(now_ms()), "image": {"width": w, "height": h},
            "counts": {"vehicles": 3, "plates": 3, "plates_read": 1 if ocr else 0}, "vehicles": vehicles, "plates": [p1, p2, p3],
            "notes": ["Mock scene: fixed boxes scaled to the uploaded image size."]}


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    """Bound to one MockState per server by start(); see the class attributes."""

    server_version = "anpr-mock/1"
    protocol_version = "HTTP/1.1"
    state: MockState
    api_key: str | None = "devkey"
    prefix: str = ""  # e.g. "/anpr" to imitate a reverse proxy that mounts the service on a sub-path
    quiet: bool = False
    company: str | None = None  # the company whose key was sent (None: admin)
    _rec: dict | None = None  # request-log entry of the request being served
    _status: int = 0

    def log_message(self, fmt: str, *args) -> None:  # never print query strings (they may carry api_key)
        if not self.quiet:
            sys.stderr.write("%s %s\n" % (self.command, urlparse(self.path).path))

    # ----- helpers
    def send_json(self, status: int, body: dict | list) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)
        self.mark(status)

    def send_bytes(self, status: int, data: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)
        self.mark(status)

    def mark(self, status: int) -> None:
        """Record the response status in the request log as soon as it is known (streams run on for long)."""
        self._status = status
        if self._rec is not None:
            self._rec["status"] = status

    def body(self) -> bytes:
        # Read once and cache: an unread body would corrupt the next request on a keep-alive connection.
        if getattr(self, "_body", None) is None:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 30 * 1024 * 1024:
                self.close_connection = True
                raise ValueError("too large")
            self._body = self.rfile.read(n) if n else b""
        return self._body

    def json_body(self) -> dict:
        raw = self.body()
        if not raw:
            return {}
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data

    def refused(self, raw_query: str, path: str) -> tuple[int, dict] | None:
        """api.rs auth(): X-API-Key, else Bearer, else (GET only) the raw api_key query value. None = go on."""
        self.company = None
        if self.api_key is None:
            return None
        key = self.headers.get("X-API-Key")
        if key is None:
            auth = self.headers.get("Authorization", "")
            if auth.startswith("Bearer ") or auth.startswith("bearer "):
                key = auth[7:]
        if key is None and self.command == "GET":
            for kv in raw_query.split("&"):
                if kv.startswith("api_key="):
                    key = kv[len("api_key="):].replace("%2B", "+").replace("%3D", "=")
                    break
        if key is not None and hmac.compare_digest(key.strip().encode("utf-8", "replace"), self.api_key.encode("utf-8")):
            return None
        adm = self.state.admin
        found = None if adm.legacy or key is None else adm.secrets.get(key.strip())
        if found is None:
            return error(401, "unauthorized", "invalid API key")
        self.company = found[0]
        how = adm.company_state(adm.companies[self.company])
        if how != "active":
            return error(403, "company_" + how, "access is switched off" if how == "disabled" else "access has expired")
        return None if COMPANY_PATHS.fullmatch(path) else error(403, "forbidden", "this key may not use this address")

    # ----- dispatch
    def do_GET(self) -> None: self.route("GET")
    def do_POST(self) -> None: self.route("POST")
    def do_PATCH(self) -> None: self.route("PATCH")
    def do_DELETE(self) -> None: self.route("DELETE")

    def route(self, method: str) -> None:
        u = urlparse(self.path)
        path, query = unquote(u.path), parse_qs(u.query)
        self._body = None
        self._status = 0
        self._rec = None
        if self.prefix:
            if path == self.prefix:
                self.send_response(301); self.send_header("Location", self.prefix + "/"); self.send_header("Content-Length", "0"); self.end_headers(); return
            if not path.startswith(self.prefix + "/"):
                return self.send_json(*error(404, "not_found", f"outside {self.prefix}/"))
            path = path[len(self.prefix):]
        rec = {"method": method, "path": path, "query": u.query, "t": time.time(), "status": 0}
        self._rec = rec
        self.state.requests.append(rec)
        try:
            if method in ("POST", "PATCH", "PUT", "DELETE"):
                self.body()
            if method == "GET" and path in ("/", "/index.html", "/static/index.html"):
                return self.send_bytes(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            if method == "GET" and path == "/v1/health":
                return self.send_json(*self.health(u.query, path))
            if method == "GET" and path == "/v1/ready":
                return self.send_json(200, {"ready": True})
            no = self.refused(u.query, path)
            if no:
                return self.send_json(*no)
            return self.dispatch(method, path, query)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return None
        except ValueError as exc:
            return self.send_json(*error(400, "bad_request", str(exc)))
        finally:
            rec["status"] = self._status
            self._rec = None

    def dispatch(self, method: str, path: str, query: dict) -> None:
        st = self.state
        one = lambda k: (query.get(k) or [None])[0]  # noqa: E731
        if not st.admin.legacy and re.match(r"/v1/(me|admin/|live|webhooks)", path):
            return self.admin_part(method, path, one)
        if self.company and re.match(r"/v1/cameras/", path) and not path.startswith(f"/v1/cameras/{self.company}."):
            return self.send_json(*error(404, "not_found", "camera not found"))
        m = re.fullmatch(r"/v1/cameras/([^/]+)(?:/(start|stop|snapshot|frame\.jpg|mjpeg|zones))?", path)
        if path == "/v1" and method == "GET":
            return self.send_json(200, {"ok": True, "service": "anpr", "version": VERSION,
                                        "base_url": f"http://{self.headers.get('Host', 'localhost')}",
                                        "auth": "X-API-Key header or Authorization: Bearer <key>" if self.api_key else "disabled",
                                        "endpoints": ["GET /v1/health", "GET /v1/ready", "POST /v1/detect", "GET|POST /v1/cameras",
                                                      "GET|PATCH|DELETE /v1/cameras/{id}", "POST /v1/cameras/{id}/start|stop|snapshot",
                                                      "GET /v1/cameras/{id}/frame.jpg", "GET /v1/cameras/{id}/mjpeg", "GET /v1/events",
                                                      "GET /v1/events/{id}", "GET /v1/events/stream (SSE)", "GET /v1/stats",
                                                      "GET|POST /v1/watchlist", "DELETE /v1/watchlist/{id}", "GET /v1/webhooks",
                                                      "POST /v1/webhooks/test", "GET /media/{path}", "GET /metrics"],
                                        "models": {"detector": "models/anpr_det.onnx", "ocr": "models/anpr_ocr_nrtr.onnx"}})
        if path == "/v1/cameras" and method == "GET":
            with st.lock:
                return self.send_json(200, {"ok": True, "cameras": [st.camera_json(c) for cid, c in st.cameras.items() if self.mine(cid)]})
        if path == "/v1/cameras" and method == "POST":
            return self.send_json(*self.create_camera(self.json_body()))
        if m:
            cid, action = m.group(1), m.group(2)
            with st.lock:
                cam = st.cameras.get(cid)
            if cam is None:
                return self.send_json(*error(404, "not_found", f"camera '{cid}' not found"))
            if action is None and method == "GET":
                with st.lock:
                    return self.send_json(200, {"ok": True, "camera": st.camera_json(cam)})
            if action is None and method == "PATCH":
                return self.send_json(*self.patch_camera(cam, self.json_body()))
            if action is None and method == "DELETE":
                with st.lock:
                    st.cameras.pop(cid, None)
                return self.send_json(200, {"ok": True})
            if action in ("start", "stop") and method == "POST":
                with st.lock:
                    cam["spec"]["enabled"] = action == "start"
                st.set_camera_state(cid, "streaming" if action == "start" else None, publish=action == "start")
                with st.lock:
                    return self.send_json(200, {"ok": True, "camera": st.camera_json(cam)})
            if action == "snapshot" and method == "POST":
                time.sleep(st.snapshot_delay)
                return self.send_json(200, self.snapshot(cid))
            if action == "frame.jpg" and method == "GET":
                if cam["state"] is None:
                    return self.send_json(*error(404, "not_found", "camera is not running"))
                jpg = synth_frame(annotate=parse_bool(one("annotate") or "1"))
                return self.send_bytes(200, jpg, "image/jpeg") if jpg else self.send_json(*error(500, "internal", "internal error (see server log)"))
            if action == "mjpeg" and method == "GET":
                if cam["state"] is None:
                    return self.send_json(*error(404, "not_found", "camera is not running"))
                try:
                    fps = float(one("fps") or 5)
                except ValueError:
                    fps = 5.0
                return self.mjpeg(cam, fps, parse_bool(one("annotate") or "1"))
            if action == "zones" and method == "GET":
                return self.send_json(200, {"ok": True, "note": "static false-positive zones are learnt per running worker; restart clears them"})
        if path == "/v1/events" and method == "GET":
            return self.send_json(200, self.query_events(query))
        if path == "/v1/events/stream" and method == "GET":
            return self.sse(one("camera_id"), parse_bool(one("unconfirmed") or "true"))
        m2 = re.fullmatch(r"/v1/events/([^/]+)", path)
        if m2 and method == "GET":
            with st.lock:
                ev = next((e for e in st.events if e["id"] == m2.group(1)), None)
            return self.send_json(200, {"ok": True, "event": ev}) if ev else self.send_json(*error(404, "not_found", "event not found"))
        if path == "/v1/stats" and method == "GET":
            if st.stats_override is not None:
                return self.send_json(200, st.stats_override)
            to = parse_time(one("to")) or now_ms()
            frm = parse_time(one("from")) or to - 86400000
            return self.send_json(200, {"ok": True, "from_ms": frm, "to_ms": to, "stats": st.stats(frm, to)})
        if path == "/v1/watchlist" and method == "GET":
            with st.lock:
                return self.send_json(200, {"ok": True, "entries": list(st.watch)})
        if path == "/v1/watchlist" and method == "POST":
            return self.send_json(*self.watch_add(self.json_body()))
        m3 = re.fullmatch(r"/v1/watchlist/(-?\d+)", path)
        if m3 and method == "DELETE":
            with st.lock:
                before = len(st.watch)
                st.watch = [w for w in st.watch if w["id"] != int(m3.group(1))]
                gone = len(st.watch) != before
            return self.send_json(200, {"ok": True}) if gone else self.send_json(*error(404, "not_found", "watchlist entry not found"))
        if path == "/v1/webhooks" and method == "GET":
            with st.lock:
                return self.send_json(200, {"ok": True, "endpoints": [{"url": "https://hooks.example.com/anpr", "events": ["plate", "alert"], "cameras": [], "secret": "***"}],
                                            "deliveries": dict(st.deliveries)})
        if path == "/v1/webhooks/test" and method == "POST":
            with st.lock:
                st.deliveries["pending"] += 1
            return self.send_json(200, {"ok": True, "queued": 1})
        if path in ("/v1/detect", "/v1/detect/scene") and method == "POST":
            return self.send_json(*self.detect())
        if path.startswith("/media/") and method == "GET":
            return self.media(path[len("/media/"):])
        if path == "/metrics" and method == "GET":
            return self.send_bytes(200, b"anpr_events_total 420\n", "text/plain; version=0.0.4")
        return self.send_json(*error(404, "not_found", f"no route for {method} {path}"))

    # ----- endpoint bodies
    def mine(self, camera_id: str) -> bool:
        return self.company is None or camera_id.startswith(self.company + ".")

    def admin_part(self, method: str, path: str, one) -> None:
        """/v1/me, /v1/admin/*, /v1/live* and /v1/webhooks*."""
        st, adm = self.state, self.state.admin
        base = f"http://{self.headers.get('Host', 'localhost')}"
        if path == "/v1/me":
            if adm.me_fails:
                adm.me_fails -= 1
                return self.send_json(*error(503, "busy", "starting"))
            with st.lock:
                c = adm.companies.get(self.company) if self.company else None
                limits = {k: c[k] for k in ("requests_per_minute", "images_per_day", "max_cameras", "expires_ms")} if c else None
                return self.send_json(200, {"ok": True, "role": "company" if c else "admin", "company": {"id": c["id"], "name": c["name"]} if c else None,
                                            "key": {k: c["keys"][0][k] for k in ("id", "name")} if c else None, "base_url": base, "docs_url": base + "/docs", "limits": limits,
                                            "today": {k: v for k, v in c["usage"][-1].items() if k != "busy_ms"} if c else None})
        if path.startswith("/v1/live"):
            with st.lock:
                cams = [x for x in adm.live() if self.mine(x["camera_id"])]
            m = re.fullmatch(r"/v1/live/([^/]+)(/frame\.jpg)?", path)
            cam = next((x for x in cams if m and x["camera_id"] == m.group(1)), None)
            if path == "/v1/live" and method == "GET":
                return self.send_json(200, {"ok": True, "cameras": cams})
            jpg = synth_frame(cam["width"] // 2, cam["height"] // 2, annotate=True) if cam and m.group(2) else None
            if jpg:
                return self.send_bytes(200, jpg, "image/jpeg")
            return self.send_json(200, {"ok": True, "camera": cam}) if cam and not m.group(2) else self.send_json(*error(404, "not_found", "no such live camera"))
        body = self.json_body() if method in ("POST", "PATCH") else {}
        if path.startswith("/v1/webhooks"):
            with st.lock:
                answer = adm.handle_hooks(st, self.company, method, path, body)
            return self.send_json(*answer)
        name = path.rsplit("/", 1)[-1]
        if method == "GET" and path.startswith("/v1/admin/database/backups/") and any(b["name"] == name for b in adm.backups):
            return self.send_bytes(200, b"SQLite format 3\x00 mock backup", "application/octet-stream")
        with st.lock:
            answer = adm.handle(st, base, method, path[len("/v1/admin"):], one, body)
        return self.send_json(*answer)

    def health(self, raw_query: str, path: str) -> tuple[int, dict]:
        """Public: only that the service runs. With an admin key also what it runs on and with."""
        short = {"status": "ok", "version": VERSION, "uptime_s": int(time.time() - START)}
        if self.refused(raw_query, path) or self.company:
            return 200, short
        with self.state.lock:
            cams = list(self.state.cameras.values())
            deliveries = dict(self.state.deliveries)
        streaming = sum(1 for c in cams if c["state"] == "streaming")
        running = sum(1 for c in cams if c["state"] is not None)
        return 200, {**short, "host": {"cpus": 4, "total_memory_mb": 3906, "used_memory_mb": 1210, "os": "Mock OS"}, "device": "cpu",
                     "providers": ["cpu"], "models": {"detector": "models/anpr_det.onnx", "ocr": "models/anpr_ocr_nrtr.onnx", "color": None},
                     "cameras": {"total": running, "streaming": streaming}, "webhooks": deliveries}

    def create_camera(self, b: dict) -> tuple[int, dict]:
        spec = camera_spec("", "", "")
        spec.update({k: v for k, v in b.items() if k in spec})
        if not spec["name"]:
            spec["name"] = spec["id"]
        problem = validate_spec(spec)
        if problem:
            return error(422, "invalid", problem)
        st = self.state
        with st.lock:
            if spec["id"] in st.cameras:
                return error(409, "conflict", f"camera '{spec['id']}' already exists")
            st.last_create = dict(b)
            c = {"spec": spec, "state": "connecting" if spec["enabled"] else None, "frames": 0, "created_ms": now_ms()}
            st.cameras[spec["id"]] = c
            return 201, {"ok": True, "camera": st.camera_json(c)}

    def patch_camera(self, cam: dict, b: dict) -> tuple[int, dict]:
        """api.rs camera_patch: top-level JSON merge; id is immutable; a masked URL keeps the stored one."""
        st = self.state
        with st.lock:
            st.last_patch = dict(b)
            new = dict(cam["spec"])
            for k, v in b.items():
                if k == "id" or (k == "url" and isinstance(v, str) and "***" in v):
                    continue
                new[k] = v
            problem = validate_spec(new)
            if problem:
                return error(422, "invalid", problem)
            cam["spec"] = {k: new.get(k) for k in camera_spec("", "", "")}
            cam["state"] = ("connecting" if cam["state"] is None else cam["state"]) if new["enabled"] else None
            return 200, {"ok": True, "camera": st.camera_json(cam)}

    def snapshot(self, cid: str) -> dict:
        w, h = 1280, 720
        scene = make_scene(w, h)
        key = f"{cid}/{datetime.now(timezone.utc).strftime('%Y%m%d')}/snap_{uuid.uuid4().hex}"
        full, ann = synth_frame(w, h), synth_frame(w, h, annotate=True)
        image = None
        if full and ann:
            self.state.remember_media(key + "_full.jpg", full)
            self.state.remember_media(key + "_annotated.jpg", ann)
            image = {"full_url": f"/media/{key}_full.jpg", "annotated_url": f"/media/{key}_annotated.jpg"}
        return {"ok": True, "timing_ms": {"decode": 4, "detect": 210, "verify": 6, "ocr": 38, "total": 262}, "image": image, "scene": scene}

    def detect(self) -> tuple[int, dict]:
        ctype = (self.headers.get("Content-Type") or "").lower()
        raw = self.body()
        fields: dict[str, bytes] = {}
        if ctype.startswith("multipart/form-data"):
            msg = BytesParser(policy=email_policy).parsebytes(b"Content-Type: " + self.headers.get("Content-Type", "").encode() + b"\r\n\r\n" + raw)
            for part in msg.iter_parts():
                name = part.get_param("name", header="content-disposition")
                if name:
                    fields["image" if name == "file" else name] = part.get_payload(decode=True) or b""
        elif ctype.startswith("application/json"):
            data = json.loads(raw or b"{}")
            if not isinstance(data, dict):
                return error(400, "bad_request", "json: expected an object")
            if data.get("image_base64"):
                b64 = str(data["image_base64"])
                fields["image"] = base64.b64decode(b64.split(",", 1)[1] if b64.startswith("data:") else b64)
            for k, v in data.items():
                if k != "image_base64":
                    fields[k] = str(v).lower().encode()
        elif ctype.startswith("image/") or ctype == "application/octet-stream":
            fields["image"] = raw
        else:
            return error(415, "unsupported_media_type", "send multipart/form-data (field 'image'), JSON {image_base64|image_url}, or a raw image/* body")
        img = fields.get("image")
        if not img:
            return error(400, "bad_request", "no image: use multipart field 'image', image_base64, image_url or a raw image body")
        w, h = 1280, 720
        if cv2 is not None and np is not None:
            dec = cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR)
            if dec is None:
                return error(422, "invalid_image", "could not decode the image")
            h, w = dec.shape[:2]
        scene = make_scene(w, h, ocr=parse_bool((fields.get("ocr") or b"true").decode("utf-8", "replace")))
        image = None
        if parse_bool((fields.get("annotate") or b"").decode()) or parse_bool((fields.get("save") or b"").decode()):
            ann = annotate_upload(img, scene)
            if ann:
                key = f"api/{datetime.now(timezone.utc).strftime('%Y%m%d')}/det_{uuid.uuid4().hex}"
                self.state.remember_media(key + "_annotated.jpg", ann)
                self.state.remember_media(key + "_full.jpg", img)
                image = {"full_url": f"/media/{key}_full.jpg", "annotated_url": f"/media/{key}_annotated.jpg"}
        time.sleep(self.state.detect_delay)
        return 200, {"ok": True, "timing_ms": {"decode": 6, "detect": 180, "verify": 5, "ocr": 31, "total": 217}, "image": image, "scene": scene}

    def query_events(self, q: dict) -> dict:
        one = lambda k: (q.get(k) or [None])[0] or None  # noqa: E731
        try:
            limit = max(1, min(500, int(one("limit") or 50)))
        except ValueError:
            limit = 50
        before = one("before")
        plate = (one("plate") or "").upper()
        fuzzy = parse_bool(one("fuzzy"))
        frm, to = parse_time(one("from")), parse_time(one("to"))
        out = []
        with self.state.lock:
            for ev in reversed(self.state.events):
                if before and re.fullmatch(r"-?\d+", before) and ev["seq"] >= int(before):
                    continue
                if not self.mine(ev["camera_id"]) or (one("company") and not self.company and not ev["camera_id"].startswith(one("company") + ".")):
                    continue
                if one("camera_id") and ev["camera_id"] != one("camera_id"):
                    continue
                if one("vehicle_type") and ev["vehicle_type"] != one("vehicle_type"):
                    continue
                if one("color") and ev["vehicle_color"] != one("color"):
                    continue
                if parse_bool(one("valid_only")) and not ev["plate_valid"]:
                    continue
                if (frm is not None and ev["ts_ms"] < frm) or (to is not None and ev["ts_ms"] > to):
                    continue
                if plate:
                    t = ev.get("plate_text") or ""
                    if plate.endswith("*"):
                        if not t.startswith(plate[:-1]):
                            continue
                    elif fuzzy:
                        if len(t) != len(plate) or sum(a != b for a, b in zip(t, plate)) > 1:
                            continue
                    elif t != plate:
                        continue
                out.append(ev)
                if len(out) >= limit:
                    break
        # api.rs: the cursor is the last seq of a full page, taken before confirmed_only filters it. Earlier server
        # builds set it on every non-empty page ("always"), which the console must survive as well.
        nxt = out[-1]["seq"] if out and (len(out) >= limit or self.state.next_before_mode == "always") else None
        if parse_bool(one("confirmed_only")):
            out = [e for e in out if e["plate_status"] == "confirmed"]
        return {"ok": True, "events": out, "next_before": nxt}

    def watch_add(self, b: dict) -> tuple[int, dict]:
        plate = re.sub(r"[^A-Z0-9]", "", str(b.get("plate", "")).upper())
        if not 4 <= len(plate) <= 14:
            return error(422, "invalid", "plate must be 4-14 letters/digits")
        exp = b.get("expires_at")
        exp_ms = None
        if isinstance(exp, (int, float)) and not isinstance(exp, bool):
            exp_ms = int(exp) * 1000 if exp < 100_000_000_000 else int(exp)
        elif isinstance(exp, str):
            exp_ms = parse_time(exp)
        with self.state.lock:
            e = {"id": self.state.watch_next, "plate": plate, "list": str(b.get("list") or "blacklist"), "label": b.get("label"), "notes": b.get("notes"),
                 "fuzzy": bool(b.get("fuzzy", True)), "created_ms": now_ms(), "expires_ms": exp_ms}
            self.state.watch_next += 1
            self.state.watch.append(e)
        return 201, {"ok": True, "entry": e}

    def media(self, rel: str) -> None:
        if ".." in rel.split("/"):
            return self.send_json(*error(404, "not_found", "media not found"))
        with self.state.lock:
            blob = self.state.media.get(rel)
        if blob is None:
            kind = "full"
            for k in ("annotated", "plate", "vehicle", "full"):
                if rel.endswith(f"_{k}.jpg"):
                    kind = k
            with self.state.lock:
                ev = next((e for e in reversed(self.state.events) if e.get(kind + "_image") == rel), None)
            plate = (ev or {}).get("plate_text") or BLACKLISTED
            blob = synth_frame(640, 360, plate, annotate=kind == "annotated", kind="full" if kind == "annotated" else kind, t=(ev or {}).get("ts_ms", 0) / 1000)
        if not blob:
            return self.send_json(*error(404, "not_found", "media not found"))
        return self.send_bytes(200, blob, "image/jpeg")

    def mjpeg(self, cam: dict, fps: float, annotate: bool) -> None:
        if cv2 is None:
            return self.send_json(*error(500, "internal", "internal error (see server log)"))
        st = self.state
        fps = max(0.5, min(15.0, fps))
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.mark(200)
        self.close_connection = True
        with st.lock:
            st.active["mjpeg"] += 1
        try:
            while not st.closing and cam["state"] is not None:
                jpg = synth_frame(640, 360, annotate=annotate)
                if jpg:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg) + jpg + b"\r\n")
                    self.wfile.flush()
                time.sleep(1.0 / fps)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            with st.lock:
                st.active["mjpeg"] -= 1

    def sse(self, cam: str | None, include_unconfirmed: bool) -> None:
        st = self.state
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.mark(200)
        self.close_connection = True
        with st.lock:
            idx = st.stream_index
            st.active["sse"] += 1
        last_ping = time.time()
        try:
            self.wfile.flush()
            while not st.closing:
                with st.lock:
                    st.lock.wait(timeout=min(1.0, st.sse_ping_s))
                    new = [x for x in st.stream if x[0] > idx]
                    if new:
                        idx = new[-1][0]
                    ping_every = st.sse_ping_s
                for _, kind, cam_id, payload in new:
                    if cam and cam != cam_id:
                        continue
                    if kind == "vehicle" and not include_unconfirmed:
                        continue
                    self.wfile.write(f"event: {kind}\ndata: {json.dumps(payload)}\n\n".encode())
                if time.time() - last_ping >= ping_every:
                    self.wfile.write(b":ping\n\n")
                    last_ping = time.time()
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            with st.lock:
                st.active["sse"] -= 1


class MockHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP/1.1 server (like a browser meets anpr-server without TLS); quiet about dropped clients."""

    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return  # a browser closed an idle keep-alive connection or an aborted request
        super().handle_error(request, client_address)


def start(host: str = "127.0.0.1", port: int = 0, key: str | None = "devkey", prefix: str = "",
          state: MockState | None = None, quiet: bool = True) -> tuple[ThreadingHTTPServer, MockState, str]:
    """Run a mock server in a background thread. Returns (server, state, base URL ending in "/")."""
    st = state or MockState()
    pre = "/" + prefix.strip("/") if prefix.strip("/") else ""
    handler = type("MockHandler", (Handler,), {"state": st, "api_key": key, "prefix": pre, "quiet": quiet})
    srv = MockHTTPServer((host, port), handler)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True).start()
    return srv, st, f"http://{host}:{srv.server_address[1]}{pre}/"


def stop(srv: ThreadingHTTPServer, st: MockState) -> None:
    """Stop accepting requests and end the long-lived SSE / MJPEG responses."""
    with st.lock:
        st.closing = True
        st.lock.notify_all()
    srv.shutdown()
    srv.server_close()


def csp_hashes() -> None:
    html = INDEX.read_text(encoding="utf-8")
    for i, body in enumerate(re.findall(r"<script>(.*?)</script>", html, re.S)):
        digest = base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode()
        print(f"script[{i}] 'sha256-{digest}'")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--key", default="devkey", help="API key the mock accepts (default: devkey)")
    ap.add_argument("--no-auth", action="store_true", help="accept requests without a key (auth disabled)")
    ap.add_argument("--interval", type=float, default=3.0, help="seconds between generated vehicle events")
    ap.add_argument("--prefix", default="", help="serve everything under this path, e.g. /anpr (reverse-proxy sub-path test)")
    ap.add_argument("--csp-hash", action="store_true", help="print CSP sha256 hashes of the inline scripts and exit")
    args = ap.parse_args()
    if args.csp_hash:
        csp_hashes()
        return 0
    srv, state, base = start(args.host, args.port, None if args.no_auth else args.key, args.prefix, quiet=False)
    state.add_company_data()
    print(f"ANPR mock API on {base}  (key: {'none, auth disabled' if args.no_auth else args.key})", flush=True)
    halt = threading.Event()
    try:
        while not halt.wait(max(0.2, args.interval * random.uniform(0.6, 1.4))):
            state.tick()
    except KeyboardInterrupt:
        pass
    finally:
        stop(srv, state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
