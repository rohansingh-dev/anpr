"""End-to-end check of the API for companies and of the admin area (no third-party packages).

Starts a built `anpr` binary on a free port with a temporary data dir and uses it the way
an operator and two VMS companies would: keys, pictures and running video as JSON, who sees
what, limits, webhooks, backup and restore. Prints a PASS/FAIL line per check. Exit code 1
if anything failed.

  python anpr-rs/tools/company_api_check.py --binary anpr-rs/target/release/anpr.exe \
      --video cars.mp4 --models models [--truth truth.json] [--samples anpr-rs/docs/samples] [--keep]

--truth is a JSON list of {"number", "from_s", "to_s"}: the plates of the vehicles in the
video. With it, every vehicle must come back exactly once and with the right plate.
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor

from e2e_check import RESULTS, Api, check, free_port, multipart, start_webhook_receiver
from openapi_check import Description

FPS = 5
DAY = 86_400_000


def now_ms() -> int:
    return int(time.time() * 1000)


def code(answer) -> str | None:
    return (answer.get("error") or {}).get("code") if isinstance(answer, dict) else None


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def png(width: int, height: int) -> bytes:
    """A grey picture."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")

    size = width.to_bytes(4, "big") + height.to_bytes(4, "big") + bytes([8, 0, 0, 0, 0])
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", size) + chunk(b"IDAT", zlib.compress((b"\0" + b"\x80" * width) * height)) + chunk(b"IEND", b"")


def until(seconds: float, ready):
    """The first true value of `ready()`, or its last one."""
    end = time.time() + seconds
    while not (value := ready()) and time.time() < end:
        time.sleep(0.1)
    return value


class Noted(Api):
    """Keeps the answers, which are compared with /v1/openapi.json at the end."""

    def __init__(self, base: str, key: str, notes: list):
        super().__init__(base, key)
        self.notes = notes

    def json(self, method: str, path: str, **kw):
        st, d = super().json(method, path, **kw)
        if not path.startswith("/v1/admin/"):
            self.notes.append((method, path, st, d))
        return st, d


class Server:
    def __init__(self, a, tmp: str):
        self.a, self.tmp, self.port, self.key = a, tmp, free_port(), "admin-key-" + uuid.uuid4().hex
        self.data, self.notes = os.path.join(tmp, "data"), []
        m = lambda n: os.path.join(os.path.abspath(a.models), n).replace("\\", "/")  # noqa: E731
        self.cfg = os.path.join(tmp, "anpr.toml")
        with open(self.cfg, "w", encoding="utf-8") as f:
            f.write(f"""
[server]
host = "127.0.0.1"
port = {self.port}
max_parallel = 2
max_queue = 4
max_body_mb = 8
[auth]
api_keys = ["{self.key}"]
[engine]
device = "cpu"
[models]
detector = "{m('plate_dfine_s.onnx')}"
vehicle_detector = "{m('vehicle_dfine_s.onnx')}"
vehicle_typer = ""
ocr = "{m('plate_ocr_lite.onnx')}"
verifier = "{m('plate_verifier.onnx')}"
[storage]
data_dir = "{self.data.replace(os.sep, '/')}"
backup_every_hours = 0
[stream]
fps = 5.0
""")
        self.log = open(os.path.join(tmp, "server.log"), "a", encoding="utf-8")
        self.proc = None

    def start(self) -> float:
        t0 = time.time()
        self.proc = subprocess.Popen([os.path.abspath(self.a.binary), "-c", self.cfg, "serve"], stdout=self.log, stderr=subprocess.STDOUT)
        api = self.api(None)
        while time.time() - t0 < 120 and self.proc.poll() is None:
            try:
                if api.req("GET", "/v1/health", key=False, timeout=3)[0] == 200:
                    return time.time() - t0
            except OSError:
                time.sleep(0.2)
        raise SystemExit(f"the server did not start; see {self.log.name}")

    def stop(self):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc = None

    def api(self, key: str | None) -> Api:
        return Noted(f"http://127.0.0.1:{self.port}", key or self.key, self.notes)


class Live:
    """Sends pictures of one camera over one connection, the way a VMS would."""

    def __init__(self, server: Server, key: str, camera: str):
        self.con = http.client.HTTPConnection("127.0.0.1", server.port, timeout=60)
        self.key, self.camera, self.events, self.answers, self.notes = key, camera, [], [], server.notes

    def send(self, jpeg: bytes, ts: int | None = None, **options):
        body = {"camera_id": self.camera, "image_base64": b64(jpeg), **options}
        if ts is not None:
            body["ts_ms"] = ts
        self.con.request("POST", "/v1/live", json.dumps(body), {"X-API-Key": self.key, "Content-Type": "application/json"})
        r = self.con.getresponse()
        d = json.loads(r.read())
        self.notes.append(("POST", "/v1/live", r.status, d))
        if r.status == 200:
            self.events += d["events"]
            self.answers.append(d)
        return r.status, d, r.headers.get("Retry-After")


def listen(api: Api, path: str, out: dict):
    """Collects live messages in a thread; `out["ended"]` is set when the server ends them."""

    def run():
        u = urllib.parse.urlsplit(api.base)
        con = http.client.HTTPConnection(u.hostname, u.port, timeout=90)
        try:
            con.request("GET", f"{path}?api_key={api.key}", headers={"Accept": "text/event-stream"})
            r = con.getresponse()
            out["status"] = r.status
            kind = None
            for raw in r:
                line = raw.decode(errors="replace").rstrip("\r\n")
                if line.startswith("event:"):
                    kind = line[6:].strip()
                elif line.startswith("data:") and kind:
                    out.setdefault("got", []).append((kind, json.loads(line[5:])))
                    kind = None
        except (OSError, http.client.HTTPException, ValueError) as e:
            out["error"] = str(e)
        out["ended"] = time.time()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def frames_of(video: str, folder: str) -> list[bytes]:
    os.makedirs(folder, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", video, "-vf", f"fps={FPS}", "-q:v", "3", os.path.join(folder, "%04d.jpg")], check=True)
    out = []
    for name in sorted(os.listdir(folder)):
        with open(os.path.join(folder, name), "rb") as f:
            out.append(f.read())
    return out


# ---------------------------------------------------------------------------------------


def companies(admin: Api):
    st, d = admin.json("POST", "/v1/admin/companies", body={"name": "Acme Vision", "contact": "it@acme.example", "max_cameras": 3})
    ok = st == 201 and d["company"]["id"] == "acme-vision" and d["api_key"].startswith("anpr_") and d["base_url"] == admin.base and d["docs_url"] == admin.base + "/docs"
    check("company added, with its key and base URL", ok, f"status {st}")
    st, b = admin.json("POST", "/v1/admin/companies", body={"name": "Beta Security", "id": "beta"})
    check("second company with a chosen id", st == 201 and b["company"]["id"] == "beta", f"status {st}")
    st, e = admin.json("POST", "/v1/admin/companies", body={"name": "Other", "id": "beta"})
    check("the same id again is refused", st == 409 and code(e) == "conflict", f"status {st} {code(e)}")
    st, e = admin.json("POST", "/v1/admin/companies", body={"name": "Bad", "id": "Bad Id"})
    check("an impossible id is refused", st == 422, f"status {st} {code(e)}")
    st, lst = admin.json("GET", "/v1/admin/companies")
    check("keys are never shown again", d["api_key"] not in json.dumps(lst) and len(lst["companies"]) == 2)
    return d["api_key"], b["api_key"]


def entrance(server: Server, acme: Api):
    st, me = acme.json("GET", "/v1/me")
    check("GET /v1/me tells whose key it is", st == 200 and me["role"] == "company" and me["company"]["id"] == "acme-vision" and me["limits"]["max_cameras"] == 3, f"status {st}")
    st, me = server.api(None).json("GET", "/v1/me")
    check("GET /v1/me with the admin key", st == 200 and me["role"] == "admin" and me["company"] is None)
    bad = []
    for path in ("/v1/admin/companies", "/v1/admin/database", "/v1/admin/settings", "/v1/admin/connections", "/metrics", "/v1/admin/database/backups/x.db"):
        st, d = acme.json("GET", path)
        if (st, code(d)) != (403, "forbidden"):
            bad.append((path, st, code(d)))
    check("the admin area is closed to companies", not bad, str(bad or ""))
    st, d = server.api("anpr_wrong").json("GET", "/v1/me")
    st2, d2 = acme.json("GET", "/v1/me", key=False)
    check("wrong and missing keys -> 401 as JSON", (st, code(d), st2, code(d2)) == (401, "unauthorized", 401, "unauthorized"))
    st, d = acme.json("GET", "/v1/nothing-here")
    st2, body, headers = acme.req("DELETE", "/v1/detect")
    allow = {k.lower(): v for k, v in headers.items()}.get("allow", "")
    check("unknown address -> 404, wrong method -> 405, both JSON", (st, code(d), st2, code(json.loads(body))) == (404, "not_found", 405, "method_not_allowed") and "POST" in allow, f"{st} {st2} {allow}")
    st, d = acme.json("GET", "/v1/health", key=False)
    st2, d2 = server.api(None).json("GET", "/v1/health")
    check("public health is short, the operator sees more", set(d) == {"status", "version", "uptime_s"} and "models" in d2, str(sorted(d)))
    for path, kind in (("/docs", b"<html"), ("/v1/openapi.json", b'"openapi"'), ("/", b"<html")):
        st, b, _ = acme.req("GET", path, key=False)
        check(f"{path} is public", st == 200 and kind in b, f"{len(b)} bytes")


def detect(server: Server, acme: Api, jpeg: bytes):
    st, d = acme.json("POST", "/v1/detect", body={"image_base64": b64(jpeg), "detail": False})
    found = [r for r in d.get("results", []) if r["status"] == "read"]
    check("/v1/detect: JSON in, plate and vehicle in JSON out", st == 200 and list(d)[:2] == ["ok", "results"] and "scene" not in d and bool(found) and found[0]["vehicle"] and found[0]["plate_box"],
          f"status {st}, {len(d.get('results', []))} vehicles, {len(found)} plates read, {d.get('timing_ms', {}).get('total', 0):.0f} ms")
    form, ctype = multipart("image", "a.jpg", jpeg, {"detail": "false"})
    same = [
        acme.json("POST", "/v1/detect", raw=form, ctype=ctype),
        acme.json("POST", "/v1/detect?detail=false", raw=jpeg, ctype="image/jpeg"),
        acme.json("POST", "/v1/detect", body={"image_base64": "data:image/jpeg;base64," + b64(jpeg), "detail": False}),
    ]
    check("the same picture as form, bare file and data address", all(s == 200 and x["results"] == d["results"] for s, x in same), str([s for s, _ in same]))
    cases = [
        ("broken JSON", dict(raw=b"{", ctype="application/json"), 400, "bad_request"),
        ("no picture", dict(body={"camera_id": "x"}), 400, "bad_request"),
        ("no base64", dict(body={"image_base64": "???"}), 400, "bad_request"),
        ("not a picture", dict(body={"image_base64": b64(b"hello")}), 422, "invalid_image"),
        ("one pixel wide", dict(raw=png(1, 700), ctype="image/png"), 422, "invalid_image"),
        ("one pixel high", dict(raw=png(700, 1), ctype="image/png"), 422, "invalid_image"),
        ("more than 8192 wide", dict(raw=png(8200, 20), ctype="image/png"), 422, "invalid_image"),
        ("text", dict(raw=b"hello", ctype="text/plain"), 415, "unsupported_media_type"),
        ("too large", dict(raw=b"x" * (9 << 20), ctype="image/jpeg"), 413, "too_large"),
        ("address in this network", dict(body={"image_url": "http://127.0.0.1/a.jpg"}), 403, "forbidden"),
        ("unknown host", dict(body={"image_url": "http://no-such-host.invalid/a.jpg"}), 403, "forbidden"),
    ]
    wrong = []
    for name, kw, want_st, want_code in cases:
        try:
            st, x = acme.json("POST", "/v1/detect", **kw)
            if (st, code(x)) != (want_st, want_code):
                wrong.append((name, st, code(x)))
        except OSError as e:  # hung up before the answer was read
            wrong.append((name, str(e)))
    try:  # refused before the server has read the picture: the answer must arrive all the same
        st, x = server.api("anpr_wrong").json("POST", "/v1/detect", raw=b"x" * (7 << 20), ctype="image/jpeg")
        if (st, code(x)) != (401, "unauthorized"):
            wrong.append(("wrong key with a large picture", st, code(x)))
    except OSError as e:
        wrong.append(("wrong key with a large picture", str(e)))
    check("mistakes are answered with a clear code", not wrong, str(wrong or f"{len(cases) + 1} cases"))


def video(server: Server, acme_key: str, beta_key: str, frames: list[bytes], truth: list[dict] | None):
    """Both companies send the same video as a camera with the same name, at the same time.
    The clock of the second one only knows seconds."""
    t0 = now_ms() - 10 * 60_000 - int(len(frames) * 1000 / FPS)
    cams = [Live(server, acme_key, "gate-1"), Live(server, beta_key, "gate-1")]
    started = time.time()

    def run(cam: Live):
        for i, jpeg in enumerate(frames):
            ts = t0 + i * 1000 // FPS
            st, d, _ = cam.send(jpeg, ts if cam is cams[0] else ts // 1000 * 1000)
            if st != 200 or d.get("skipped") == "out_of_order":
                return f"picture {i}: status {st} {code(d)}"
        return None

    with ThreadPoolExecutor(2) as pool:
        problems = [p for p in pool.map(run, cams) if p]
    took = time.time() - started
    acme, beta = cams
    n = len(frames)
    analysed = sum(a["analysed"] for a in acme.answers)
    ms = sorted(a["timing_ms"]["total"] for a in acme.answers if a["analysed"])
    check("/v1/live: a whole video as pictures, two companies at once", not problems and len(acme.answers) == n == acme.answers[-1]["frame"],
          str(problems or f"{n} pictures each in {took:.1f} s, {analysed} analysed, half of them within {ms[len(ms) // 2]:.0f} ms"))
    first = acme.answers[0]
    check("the answer names the camera with the company in front", first["camera_id"] == "acme-vision.gate-1" and beta.answers[0]["camera_id"] == "beta.gate-1" and first["image"]["width"] > 0)
    drawn = [r for a in acme.answers for r in a["results"]]
    check("results carry boxes, colour and track numbers", bool(drawn) and all(r["track_id"] is not None for r in drawn) and any(r["color"] for r in drawn) and {r["status"] for r in drawn} <= {"confirmed", "reading", "none"},
          f"{len(drawn)} results, {len({r['track_id'] for r in drawn})} tracks")
    return cams, t0


def finish(server: Server, cams: list[Live], truth: list[dict] | None):
    acme = server.api(cams[0].key)
    st, d = acme.json("GET", "/v1/live")
    cam = (d.get("cameras") or [{}])[0]
    check("GET /v1/live lists the camera", st == 200 and [c["camera_id"] for c in d["cameras"]] == ["acme-vision.gate-1"] and cam["frames"] == len(cams[0].answers) and cam["company"] == "acme-vision",
          f"plates {cam.get('plate_width_px')} px wide, advice {cam.get('advice')!r}")
    st, b, _ = acme.req("GET", "/v1/live/gate-1/frame.jpg")
    check("last picture with boxes", st == 200 and b[:2] == b"\xff\xd8", f"{len(b)} bytes")
    st, d = acme.json("DELETE", "/v1/live/gate-1")
    cams[0].events += d.get("events", [])
    st2, d2 = acme.json("GET", "/v1/live")
    check("DELETE ends it and returns the rest", st == 200 and d2["cameras"] == [], f"{len(d.get('events', []))} more events")
    st, d = server.api(cams[1].key).json("DELETE", "/v1/live/beta.gate-1")
    cams[1].events += d.get("events", [])
    for cam in cams:
        ids = [e["id"] for e in cam.events]
        plates = [e["plate_text"] for e in cam.events if e["plate_status"] == "confirmed"]
        name = cam.events[0]["camera_id"].split(".")[0] if cam.events else "?"
        if truth:
            want = [t["number"] for t in truth]
            check(f"{name}: every vehicle once, with the right plate", sorted(plates) == sorted(want) and len(set(ids)) == len(ids),
                  f"{sum(p in want for p in plates)} of {len(want)} plates right, {len(plates)} confirmed, {len(ids)} events")
        else:
            check(f"{name}: events, each once", bool(ids) and len(set(ids)) == len(ids), f"{len(ids)} events, {len(plates)} plates confirmed")
    return cams[0].events, cams[1].events


def go_quiet(server: Server, key: str, frames: list[bytes], truth: list[dict] | None) -> tuple[Live, float]:
    """Sends three pictures of a vehicle, too few to be sure of its plate, and then no more."""
    start = int((truth[0]["from_s"] + 0.4) * FPS) if truth else len(frames) // 3
    cam, t0 = Live(server, key, "quiet"), now_ms() - 1000
    for i, jpeg in enumerate(frames[start:start + 3]):
        cam.send(jpeg, t0 + i * 1000 // FPS)
    return cam, time.time()


def after_quiet(server: Server, cam: Live, quiet_since: float, frames: list[bytes]):
    """A camera ends after a minute; what it still knew comes with its next answer."""
    api = server.api(cam.key)
    ended = until(70, lambda: api.json("GET", "/v1/live/quiet")[0] == 404)
    stored = [e["id"] for e in api.json("GET", "/v1/events?camera_id=quiet")[1]["events"]]
    known = [e["id"] for e in cam.events]
    tracks = [r["track_id"] for a in cam.answers for r in a["results"]]
    before = len(cam.answers)
    first = cam.send(frames[-1])[1]
    second = cam.send(frames[-1])[1]
    for jpeg in frames[len(frames) // 3:len(frames) // 3 + 10]:
        cam.send(jpeg)
    later = [r["track_id"] for a in cam.answers[before + 2:] for r in a["results"]]
    check("a camera that ended by itself: its last events come with the next answer, once",
          ended and first["frame"] == 1 and bool(first["events"]) and sorted(known + [e["id"] for e in first["events"]]) == sorted(stored) and second["events"] == [],
          f"ended after {time.time() - quiet_since:.0f} s, {len(first['events'])} events")
    check("track numbers go on after that", bool(tracks) and bool(later) and min(later) > max(tracks), f"{sorted(set(tracks))}, then {sorted(set(later))}")
    api.json("DELETE", "/v1/live/quiet")


def read_by_server(server: Server, admin: Api, video_file: str, hooks: list[dict], hook_url: str):
    """Cameras of a company that the server reads itself: its limits hold for them too."""
    st, d = admin.json("POST", "/v1/admin/companies", body={"name": "Filmed", "images_per_day": 12, "allow_lan": True})
    api, day = server.api(d["api_key"]), lambda: admin.json("GET", "/v1/admin/companies/filmed")[1]["company"]["today"]
    admin.json("POST", "/v1/cameras", body={"id": "filmed.road", "url": video_file.replace(os.sep, "/"), "loop_file": True, "fps": 10})
    camera = lambda: api.json("GET", "/v1/cameras/road")[1]["camera"]  # noqa: E731
    paused = until(20, lambda: camera()["paused"])
    used = day()
    check("a camera the server reads counts against the company's day, then pauses", paused == "daily_limit" and used["images"] == 12 and used["busy_ms"] > 0 and used["requests"] < 400, json.dumps(used))
    admin.json("PATCH", "/v1/admin/companies/filmed", body={"images_per_day": 0})
    until(20, lambda: camera()["paused"] is None and day()["images"] > 12)
    events = until(20, lambda: [e for e in api.json("GET", "/v1/events")[1]["events"] if e["plate_status"] == "confirmed"])
    c = camera()
    st, jpeg, _ = api.req("GET", c["frame_url"])
    check("it goes on when the limit is lifted", bool(events) and c["paused"] is None and day()["plates"] > 0 and c["frame_url"].startswith("/v1/") and st == 200 and jpeg[:2] == b"\xff\xd8",
          f"{len(events or [])} plates, picture {st}")
    # Addresses of this machine, entered by the operator so that nothing refuses them earlier.
    heard, said = len(hooks), {}
    for name, url in (("web", hook_url), ("rtsp", hook_url.replace("http:", "rtsp:"))):
        admin.json("POST", "/v1/cameras", body={"id": f"filmed.{name}", "url": url})
        said[name] = until(20, lambda: (api.json("GET", f"/v1/cameras/{name}")[1]["camera"]["status"] or {}).get("last_error")) or ""
        snap = api.json("POST", f"/v1/cameras/{name}/snapshot")
        said[name + " snapshot"] = f"{snap[0]} {snap[1].get('error', {}).get('message')}"
    check("company cameras never lead into this machine", all("not allowed" in t for t in said.values()) and len(hooks) == heard, str(said["web"])[:60])
    st, d = admin.json("DELETE", "/v1/admin/companies/filmed")
    kept = len(admin.json("GET", "/v1/events?company=filmed&limit=500")[1]["events"])
    st2, d2 = admin.json("DELETE", "/v1/admin/companies/filmed?data=delete")
    st3 = admin.json("DELETE", "/v1/admin/companies/filmed?data=delete")[0]
    folders = [f for f in os.listdir(os.path.join(server.data, "evidence")) if f.startswith("filmed")]
    check("a company removed without its data; the data later", (st, d["events_deleted"], st2, d2.get("events_deleted"), st3, folders) == (200, 0, 200, kept, 404, []) and kept > 0, f"{kept} events kept, then deleted")


def polling(acme: Api, events: list[dict]):
    seen, after = [], 0
    while True:
        st, d = acme.json("GET", f"/v1/events?after={after}&limit=2")
        if not d["events"]:
            break
        seen += d["events"]
        after = d["next_after"]
    seqs = [e["seq"] for e in seen]
    check("polling with after: all events once, oldest first", seqs == sorted(set(seqs)) and {e["id"] for e in seen} == {e["id"] for e in events} and d["next_after"] == after, f"{len(seen)} events in pages of 2")
    one = next(e for e in seen if e.get("full_image_url"))
    same = next(e for e in events if e["id"] == one["id"])
    check("the event in the answer is the stored one", {k: v for k, v in same.items() if k != "extra"} == {k: v for k, v in one.items() if k != "extra"})
    st, b, _ = acme.req("GET", one["full_image_url"][one["full_image_url"].index("/media/"):])
    check("its picture can be fetched", st == 200 and b[:2] == b"\xff\xd8", f"{len(b)} bytes")
    st, d = acme.json("GET", "/v1/events?after=987654321&limit=500")
    check("a number from another database starts from the beginning", len(d["events"]) == len(seen) and d["next_after"] == seqs[-1], f"{len(d['events'])} events")
    st, d = acme.json("GET", "/v1/events?after=x")
    check("a wrong number is an error, not an empty list", st == 400, f"status {st}")
    return one


def separation(admin: Api, acme: Api, beta: Api, event: dict, acme_events: int):
    """Everything of one company, asked for with the key of the other."""
    st, w = acme.json("POST", "/v1/watchlist", body={"plate": "KA05MN1234", "label": "acme entry"})
    st2, h = acme.json("POST", "/v1/webhooks", body={"url": "https://vms.example.com/anpr", "cameras": ["gate-1"]})
    check("company webhook added, secret made", st2 == 201 and h["secret"].startswith("whsec_") and h["endpoint"]["cameras"] == ["acme-vision.gate-1"] and h["endpoint"]["company"] == "acme-vision", f"status {st2}")
    st, c = acme.json("POST", "/v1/cameras", body={"id": "yard", "url": "rtsp://user:secret@8.8.8.8/live", "enabled": False})
    check("company camera added under its prefix", st == 201 and c["camera"]["id"] == "acme-vision.yard" and "secret" not in json.dumps(c), f"status {st}")
    media = event["full_image_url"][event["full_image_url"].index("/media/"):]
    wid, hid, cam = w["entry"]["id"], h["endpoint"]["id"], "acme-vision.yard"
    leaks = []
    for method, path in [
        ("GET", f"/v1/events/{event['id']}"), ("GET", media), ("GET", media.replace("/media/", "/media/beta.x/../")), ("GET", media.replace("/media/", "/media/beta.x%5c..%5c")),
        ("GET", "/v1/live/acme-vision.gate-1"), ("DELETE", "/v1/live/acme-vision.gate-1"), ("GET", "/v1/live/acme-vision.gate-1/frame.jpg"),
        ("GET", f"/v1/cameras/{cam}"), ("PATCH", f"/v1/cameras/{cam}"), ("DELETE", f"/v1/cameras/{cam}"), ("POST", f"/v1/cameras/{cam}/start"), ("POST", f"/v1/cameras/{cam}/stop"),
        ("POST", f"/v1/cameras/{cam}/snapshot"), ("GET", f"/v1/cameras/{cam}/frame.jpg"), ("GET", f"/v1/cameras/{cam}/mjpeg"), ("GET", f"/v1/cameras/{cam}/zones"),
        ("DELETE", f"/v1/watchlist/{wid}"), ("DELETE", f"/v1/webhooks/{hid}"), ("POST", f"/v1/webhooks/{hid}/test"),
    ]:
        st, b, _ = beta.req(method, path, body={} if method in ("PATCH", "POST") else None, timeout=20)
        if st != 404 or b"acme entry" in b:
            leaks.append((method, path.replace(event["id"], "<event>"), st))
    check("what belongs to another company does not exist", not leaks, str(leaks or "19 addresses"))
    lists = {}
    for path in ("/v1/events?limit=500", "/v1/events?company=acme-vision&limit=500", "/v1/events?camera_id=acme-vision.gate-1", "/v1/live", "/v1/cameras", "/v1/watchlist", "/v1/watchlist?company=acme-vision", "/v1/webhooks"):
        lists[path] = beta.json("GET", path)[1]
    told = [p for p, d in lists.items() if "acme" in json.dumps(d).lower()]
    check("lists show only one's own", not told and lists["/v1/cameras"]["cameras"] == [] and lists["/v1/webhooks"]["endpoints"] == [] and len(lists["/v1/events?limit=500"]["events"]) > 0, str([(p, json.dumps(lists[p])[:200]) for p in told] or ""))
    both = beta.json("GET", f"/v1/stats?from=0&company=acme-vision")[1]["stats"]
    own = admin.json("GET", "/v1/stats?from=0&company=beta")[1]["stats"]
    check("statistics count only one's own", both["totals"] == own["totals"] and sum(both["totals"].values() if isinstance(both["totals"], dict) else [both["totals"]]) > 0, json.dumps(both["totals"])[:120])
    st, d = admin.json("GET", "/v1/events?company=acme-vision&limit=500")
    check("the operator can filter by company", len(d["events"]) == acme_events and all(e["camera_id"].startswith("acme-vision.") for e in d["events"]), f"{len(d['events'])} events")
    refused = []
    for url in ("C:/Windows/win.ini", "file:///etc/passwd", "rtsp://127.0.0.1/x", "http://169.254.169.254/latest", "rtsp://192.168.1.10/x", "rtmp://0.0.0.0/live?listen=1"):
        st, d = beta.json("POST", "/v1/cameras", body={"id": "evil", "url": url})
        if st != 422:
            refused.append((url, st))
    check("cameras: no files, no addresses inside this network", not refused, str(refused or "6 addresses"))
    refused = []
    for url in ("http://127.0.0.1:9/x", "http://10.0.0.5/x", "file:///x", "http://user:pw@example.com/x"):
        st, d = beta.json("POST", "/v1/webhooks", body={"url": url})
        if st != 422:
            refused.append((url, st))
    check("webhooks: no addresses inside this network", not refused, str(refused or "4 addresses"))
    st, d = admin.json("GET", "/v1/watchlist")
    st2, d2 = admin.json("GET", "/v1/watchlist?company=acme-vision")
    check("the operator's own watch list is separate", d["entries"] == [] and len(d2["entries"]) >= 1)


def limits(server: Server, admin: Api, frames: list[bytes]):
    st, d = admin.json("POST", "/v1/admin/companies", body={"name": "Limited", "images_per_day": 2, "max_cameras": 1})
    api = server.api(d["api_key"])
    bad = api.json("POST", "/v1/detect", body={"image_base64": b64(b"x")})[0]
    sent = [api.req("POST", "/v1/detect", body={"image_base64": b64(frames[0]), "detail": False}) for _ in range(3)]
    retry = {k.lower(): v for k, v in sent[2][2].items()}.get("retry-after")
    check("pictures per day; unreadable ones do not count", bad == 422 and [s for s, _, _ in sent] == [200, 200, 429] and code(json.loads(sent[2][1])) == "daily_limit" and int(retry) > 0, f"{[s for s, _, _ in sent]}, retry after {retry} s")
    admin.json("PATCH", "/v1/admin/companies/limited", body={"images_per_day": 0})
    a, b = Live(server, d["api_key"], "one"), Live(server, d["api_key"], "two")
    broken = [Live(server, d["api_key"], f"broken-{n}").send(b"nothing")[0] for n in range(3)]
    check("unreadable pictures do not take places of cameras", broken == [422] * 3 and api.json("GET", "/v1/live")[1]["cameras"] == [], str(broken))
    first, second = a.send(frames[0]), b.send(frames[0])
    again = a.send(frames[1])
    check("cameras at the same time", (first[0], second[0], code(second[1]), again[0]) == (200, 429, "camera_limit", 200) and int(second[2]) > 0, f"{first[0]}, {second[0]}, {again[0]}")
    # Entered as a camera the server reads, but switched off; meanwhile its pictures are sent.
    register = lambda name: api.json("POST", "/v1/cameras", body={"id": name, "url": "rtsp://8.8.8.8/x", "enabled": False})[0]
    api.json("DELETE", "/v1/live/one")
    entered, sends, other = register("one"), a.send(frames[2])[0], register("three")
    check("a camera that is registered and sends pictures counts once", (entered, sends, other) == (201, 200, 429), f"{entered}, {sends}, {other}")
    api.json("DELETE", "/v1/live/one")
    api.json("DELETE", "/v1/cameras/one")
    # A live camera of the operator whose name begins like a company.
    ours = Live(server, server.key, "gamma.gate")
    ours.send(frames[0])
    st, d1 = admin.json("POST", "/v1/admin/companies", body={"name": "Gamma", "id": "gamma"})
    st2, d2 = admin.json("POST", "/v1/admin/companies", body={"name": "Gamma"})
    kept = admin.json("GET", "/v1/live/gamma.gate")[1].get("camera", {})
    check("a new company does not take over a running camera", (st, code(d1), st2, d2["company"]["id"], kept.get("company", 0)) == (409, "conflict", 201, "gamma-2", None), f"{st} {code(d1)}, {d2['company']['id']}")
    admin.json("DELETE", "/v1/live/gamma.gate")
    admin.json("DELETE", "/v1/admin/companies/gamma-2?data=delete")
    admin.json("PATCH", "/v1/admin/companies/limited", body={"requests_per_minute": 3})
    got = [api.req("GET", "/v1/me") for _ in range(8)]
    last = {k.lower(): v for k, v in got[-1][2].items()}.get("retry-after")
    check("calls per minute", got[-1][0] == 429 and code(json.loads(got[-1][1])) == "rate_limited" and 1 <= int(last) <= 60, f"{[s for s, _, _ in got]}")
    admin.json("PATCH", "/v1/admin/companies/limited", body={"requests_per_minute": 0, "enabled": False})
    off = api.json("GET", "/v1/me")
    live = [c["camera_id"] for c in admin.json("GET", "/v1/live")[1]["cameras"] if c["company"] == "limited"]
    admin.json("PATCH", "/v1/admin/companies/limited", body={"enabled": True, "expires_ms": now_ms() - DAY})
    ended = api.json("GET", "/v1/me")
    admin.json("PATCH", "/v1/admin/companies/limited", body={"expires_ms": None})
    on = api.json("GET", "/v1/me")[0]
    st, d = admin.json("POST", "/v1/admin/companies", body={"name": "Hasty", "images_per_day": 3, "max_cameras": 2})
    hasty = server.api(d["api_key"])
    with ThreadPoolExecutor(8) as pool:
        read = list(pool.map(lambda _: hasty.json("POST", "/v1/detect", body={"image_base64": b64(frames[0]), "detail": False})[0], range(6)))
        made = list(pool.map(lambda i: hasty.json("POST", "/v1/cameras", body={"id": f"c{i}", "url": "rtsp://8.8.8.8/x", "enabled": False})[0], range(8)))
    today = hasty.json("GET", "/v1/me")[1]["today"]["images"]
    held = len(hasty.json("GET", "/v1/cameras")[1]["cameras"])
    check("limits hold for calls at the same moment", (read.count(200), today, made.count(201), held) == (3, 3, 2, 2) and set(read) <= {200, 429, 503} and set(made) == {201, 429}, f"3 pictures: {read}; 2 cameras: {made}")
    check("switched off, ended, and open again", (off[0], code(off[1]), ended[0], code(ended[1]), on) == (403, "company_disabled", 403, "company_expired", 200) and live == [], f"{off[0]} {ended[0]} {on}")


def odd_pictures(server: Server, key: str, frames: list[bytes]):
    cam = Live(server, key, "odd")
    t = now_ms() - 60_000
    cam.send(frames[0], t)
    late = cam.send(frames[1], t - 2_000)[1]
    restart = cam.send(frames[1], t - 40_000)[1]
    ahead = cam.send(frames[2], now_ms() + 5 * 3_600_000)[1]
    seconds = cam.send(frames[3], int(time.time()))[1]
    none = cam.send(frames[4])[1]
    check("late, restarted, future and missing times", (late["analysed"], late.get("skipped"), restart["analysed"], "warning" in ahead, "warning" in seconds, "warning" in none, none["ok"]) == (False, "out_of_order", True, True, True, False, True),
          f"late: {late.get('skipped')}, future: {ahead.get('warning')}")
    st, d, _ = cam.send(b"nothing")
    ok = cam.send(frames[5])[0]
    check("a broken picture does not end the camera", (st, code(d), ok) == (422, "invalid_image", 200))
    st = [Live(server, key, name).send(frames[0])[0] for name in ("", "a b", "../x", "x.", "-x", "x" * 80)]
    check("impossible camera names are refused", st == [422] * 6, str(st))
    server.api(key).json("DELETE", "/v1/live/odd")


def overload(server: Server, acme_key: str, beta_key: str, jpeg: bytes):
    acme, beta = server.api(acme_key), server.api(beta_key)
    body = {"image_base64": b64(jpeg), "detail": False}
    with ThreadPoolExecutor(20) as pool:
        many = [pool.submit(acme.req, "POST", "/v1/detect", body) for _ in range(18)]
        time.sleep(0.05)
        t0 = time.time()
        st = beta.req("POST", "/v1/detect", body)[0]
        waited = time.time() - t0
        got = [f.result() for f in many]
    busy = [r for r in got if r[0] == 503]
    good = sum(r[0] == 200 for r in got)
    heads = [{k.lower(): v for k, v in r[2].items()}.get("retry-after") for r in busy]
    check("a burst of one company: some 503 busy, the other company is served", st == 200 and good + len(busy) == 18 and busy and good and all(heads) and all(code(json.loads(r[1])) == "busy" for r in busy),
          f"{good} served, {len(busy)} busy, the other company waited {waited:.2f} s")


def admin_area(server: Server, admin: Api, acme_key: str, pictures: int, hooks: list[dict], hook_url: str):
    st, d = admin.json("GET", "/v1/admin/companies/acme-vision")
    c = d["company"]
    check("usage of the company", st == 200 and len(d["usage"]) == 31 and d["usage"][-1]["images"] == c["today"]["images"] >= pictures and c["today"]["plates"] > 0 and c["today"]["busy_ms"] > 0 and c["month"]["images"] == c["today"]["images"], json.dumps(c["today"]))
    st, d = admin.json("GET", "/v1/admin/connections")
    mine = [x for x in d["clients"] if x["company"] == "acme-vision"]
    refused = [x for x in d["clients"] if x["refused"]]
    check("connections: who calls, wrong keys, load", st == 200 and mine and mine[0]["ip"] == "127.0.0.1" and mine[0]["requests"] > pictures and refused and refused[0]["last_error"] == "unauthorized" and d["load"]["rejected"] > 0 and d["load"]["running"] == 0, json.dumps(d["load"]))
    st, d = admin.json("GET", "/v1/admin/requests?company=acme-vision&errors=true&limit=50")
    check("latest calls with their errors", st == 200 and d["requests"] and all(r["company"] == "acme-vision" and r["error"] for r in d["requests"]) and "api_key" not in json.dumps(d), str(sorted({r["error"] for r in d["requests"]})))
    # webhooks of the operator
    st, h = admin.json("POST", "/v1/webhooks", body={"url": hook_url, "secret": "a-secret-for-the-check"})
    st2, t = admin.json("POST", f"/v1/webhooks/{h['endpoint']['id']}/test")
    deadline = time.time() + 8
    while not hooks and time.time() < deadline:
        time.sleep(0.05)
    check("webhook added while running, signed delivery", st == 201 and t.get("queued") == 1 and hooks and hooks[0]["event"] == "test" and hooks[0]["sig_ok"], f"status {st}, {len(hooks)} deliveries")
    st = admin.json("DELETE", f"/v1/webhooks/{h['endpoint']['id']}")[0]
    n = admin.json("POST", "/v1/webhooks/test")[1]["queued"]
    check("webhook removed", st == 200 and n == 0, f"status {st}")
    # settings
    st, d = admin.json("PATCH", "/v1/admin/settings", body={"retention_days": 45, "backup_keep": 3})
    st2, bad = admin.json("PATCH", "/v1/admin/settings", body={"retention_days": -1})
    check("settings changed, nonsense refused", st == 200 and d["settings"]["retention_days"] == 45 and d["defaults"]["retention_days"] == 30 and st2 == 422, f"{st} {st2}")


def database(admin: Api, tmp: str) -> str:
    st, d = admin.json("GET", "/v1/admin/database")
    db = d["database"]
    check("database: size, tables, disk", st == 200 and db["size_bytes"] > 0 and any(t["name"] == "events" and t["rows"] > 0 for t in db["tables"]) and d["disk"]["free_bytes"] > 0 and d["settings"]["retention_days"] == 45, f"{db['size_bytes'] // 1024} KB, {len(db['tables'])} tables")
    st, d = admin.json("POST", "/v1/admin/database/check")
    st2, o = admin.json("POST", "/v1/admin/database/optimize")
    st3, c = admin.json("POST", "/v1/admin/database/cleanup", body={})
    st4, zero = admin.json("POST", "/v1/admin/database/cleanup", body={"older_than_days": 0})
    check("check, tidy up, clean up", (st, d.get("healthy"), st2, st3, st4) == (200, True, 200, 200, 422) and "report" in c and o["bytes_after"] > 0, f"{st} {st2} {st3} {st4}")
    st, b = admin.json("POST", "/v1/admin/database/backups")
    name = b["backup"]["name"]
    st2, data, headers = admin.req("GET", f"/v1/admin/database/backups/{name}")
    copy = os.path.join(tmp, "copy.db")
    with open(copy, "wb") as f:
        f.write(data)
    con = sqlite3.connect(copy)
    rows = con.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    con.close()
    check("backup made and downloaded, a complete database", (st, st2) == (201, 200) and rows > 0 and len(data) == b["backup"]["bytes"], f"{rows} events, {len(data) // 1024} KB")
    bad = [admin.json(m, f"/v1/admin/database/backups/{n}")[0] for m in ("GET", "DELETE") for n in ("..%2Fanpr.db", "..%5Canpr.db", "nothing.db", "anpr.db")]
    check("only backups can be fetched or deleted", set(bad) <= {404, 422}, str(bad))
    return name


def removal(server: Server, admin: Api, acme_key: str, beta_key: str, frames: list[bytes]):
    """One company goes, with everything it has, while it is still sending."""
    beta = server.api(beta_key)
    before = len(beta.json("GET", "/v1/events?limit=500")[1]["events"])
    cam, stop, seen = Live(server, acme_key, "last"), threading.Event(), []

    def send():
        i = 0
        while not stop.is_set():
            st, d, _ = cam.send(frames[i % len(frames)])
            seen.append(st)
            if st == 401:
                return
            i += 1

    t = threading.Thread(target=send)
    t.start()
    time.sleep(1.0)
    st, d = admin.json("DELETE", "/v1/admin/companies/acme-vision?data=delete")
    t.join(10)
    stop.set()
    left = admin.json("GET", "/v1/events?company=acme-vision")[1]["events"]
    live = [c["camera_id"] for c in admin.json("GET", "/v1/live")[1]["cameras"] if c["company"] == "acme-vision"]
    cams = [c["id"] for c in admin.json("GET", "/v1/cameras")[1]["cameras"] if c["id"].startswith("acme-vision.")]
    folders = [f for f in os.listdir(os.path.join(server.data, "evidence")) if f.startswith("acme-vision")]
    after = len(beta.json("GET", "/v1/events?limit=500")[1]["events"])
    check("company removed with its data while it was sending", st == 200 and d["events_deleted"] > 0 and seen[-1] == 401 and not left and not live and not cams and not folders and after == before,
          f"{d.get('events_deleted')} events and {d.get('files_deleted')} pictures deleted; the other company keeps {after}")


def samples(server: Server, key: str, folder: str, pictures: str, jpeg: str):
    """The programs from the guide, against the real server."""
    env = {**os.environ, "ANPR_URL": f"http://127.0.0.1:{server.port}", "ANPR_KEY": key}
    source = lambda kind: os.path.join(folder, f"detect_and_live.{kind}").replace("\\", "/")
    programs = {k: [tool, source(k)] for k, tool in (("py", sys.executable), ("js", shutil.which("node")), ("sh", shutil.which("bash"))) if tool}
    # The C# compiler that is part of Windows.
    csc = os.path.join(os.environ.get("SystemRoot", ""), "Microsoft.NET", "Framework64", "v4.0.30319", "csc.exe")
    if os.path.exists(csc):
        exe = os.path.join(os.path.abspath(server.tmp), "detect_and_live.exe")
        built = subprocess.run([csc, "/nologo", "/out:" + exe, "/r:System.Net.Http.dll", "/r:System.Runtime.Serialization.dll", source("cs").replace("/", "\\")], capture_output=True, text=True, errors="replace")
        check("sample program .cs can be compiled", built.returncode == 0, built.stdout[-300:].strip())
        programs["cs"] = [exe]

    def run(kind: str):
        out = []
        for args in (["me"], ["detect", jpeg], ["live", f"sample-{kind}", pictures]):
            r = subprocess.run(programs[kind] + args, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=100)
            out.append((r.returncode, r.stdout + r.stderr))
        return kind, out

    with ThreadPoolExecutor(4) as pool:
        for kind, out in pool.map(run, programs):
            text = out[2][1]
            stored = [e["id"] for e in server.api(key).json("GET", f"/v1/events?camera_id=sample-{kind}&limit=500")[1]["events"]]
            ok = all(c == 0 for c, _ in out) and "beta" in out[0][1] and bool(stored)
            if kind != "sh":  # curl shows the answers but does not fetch what came after the last picture
                ok = ok and all(text.count(i) == 1 for i in stored)
            check(f"sample program .{kind}", ok, f"{len(stored)} events" if ok else str([(c, t[-300:]) for c, t in out]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--truth")
    ap.add_argument("--samples")
    ap.add_argument("--keep", action="store_true", help="keep the temporary data dir")
    a = ap.parse_args()
    truth = json.load(open(a.truth, encoding="utf-8")) if a.truth else None
    tmp = tempfile.mkdtemp(prefix="anpr_company_")
    server = Server(a, tmp)
    receiver, hooks = start_webhook_receiver("a-secret-for-the-check")
    t_all = time.time()
    try:
        frames = frames_of(a.video, os.path.join(tmp, "frames"))
        check("server starts", True, f"{server.start():.1f} s")
        admin = server.api(None)
        acme_key, beta_key = companies(admin)
        acme, beta = server.api(acme_key), server.api(beta_key)
        entrance(server, acme)
        quiet, quiet_since = go_quiet(server, beta_key, frames, truth)
        # a picture with a car close to the camera
        close = frames[int((truth[0]["to_s"] - 0.4) * FPS)] if truth else max(frames, key=len)
        detect(server, acme, close)

        # live messages of both, one of them with a key that is taken away later
        extra = admin.json("POST", "/v1/admin/companies/acme-vision/keys", body={"name": "Second"})[1]
        heard = [{}, {}, {}]
        listen(acme, "/v1/events/stream", heard[0])
        listen(beta, "/v1/events/stream", heard[1])
        listen(server.api(extra["api_key"]), "/v1/events/stream", heard[2])
        if truth:  # the same plate on three watch lists
            for api, label in ((acme, "acme list"), (beta, "beta list"), (admin, "operator list")):
                api.json("POST", "/v1/watchlist", body={"plate": truth[1]["number"], "label": label, "fuzzy": False})
        time.sleep(0.3)
        cams, _ = video(server, acme_key, beta_key, frames, truth)
        events, beta_events = finish(server, cams, truth)
        if truth:
            hits = [[x["label"] for e in evs for x in e["watchlist_hits"]] for evs in (events, beta_events)]
            check("watch lists: each company only gets its own hits", hits == [["acme list"], ["beta list"]], str(hits))
            wid = admin.json("GET", "/v1/watchlist")[1]["entries"][0]["id"]
            admin.json("DELETE", f"/v1/watchlist/{wid}")
        time.sleep(0.5)
        got = [{d.get("camera_id") for _, d in h.get("got", [])} for h in heard]
        check("live messages reach only their company", got[0] == {"acme-vision.gate-1"} and got[1] == {"beta.gate-1"} and got[2] == got[0], str(got))
        revoked = time.time()
        st = admin.json("DELETE", f"/v1/admin/companies/acme-vision/keys/{extra['key']['id']}")[0]
        check("a removed key stops at once", st == 200 and server.api(extra["api_key"]).json("GET", "/v1/me")[0] == 401 and acme.json("GET", "/v1/me")[0] == 200)

        one = polling(acme, events)
        separation(admin, acme, beta, one, len(events))
        odd_pictures(server, beta_key, frames)
        limits(server, admin, frames)
        overload(server, acme_key, beta_key, close)
        admin_area(server, admin, acme_key, sum(x["analysed"] for x in cams[0].answers), hooks, f"http://127.0.0.1:{receiver.server_address[1]}/hook")
        name = database(admin, tmp)
        while "ended" not in heard[2] and time.time() - revoked < 15:
            time.sleep(0.2)
        check("its open event stream was ended, the others go on", "ended" in heard[2] and "ended" not in heard[0], f"after {heard[2].get('ended', 0) - revoked:.1f} s")
        if a.samples:
            some = os.path.join(tmp, "some")
            os.makedirs(some)
            for i in range(int(1.5 * FPS), int(7 * FPS)):
                shutil.copy(os.path.join(tmp, "frames", f"{i + 1:04d}.jpg"), some)
            jpeg = os.path.join(tmp, "close.jpg")
            with open(jpeg, "wb") as f:
                f.write(close)
            samples(server, beta_key, a.samples, some.replace("\\", "/"), jpeg.replace("\\", "/"))
        read_by_server(server, admin, os.path.abspath(a.video), hooks, f"http://127.0.0.1:{receiver.server_address[1]}/camera")
        after_quiet(server, quiet, quiet_since, frames)
        removal(server, admin, acme_key, beta_key, frames)

        # back to the time before the company was removed
        st, d = admin.json("POST", f"/v1/admin/database/backups/{name}/restore")
        pending = admin.json("GET", "/v1/admin/database")[1]["database"]["restore_pending"]
        check("restore is prepared", st == 200 and d["restart_needed"] and pending == name, f"status {st}")
        time.sleep(6)  # usage counters are written every 5 seconds
        server.stop()
        took = server.start()
        db = admin.json("GET", "/v1/admin/database")[1]["database"]
        st, me = acme.json("GET", "/v1/me")
        n = len(acme.json("GET", "/v1/events?limit=500")[1]["events"])
        check("after the restart the company is back", st == 200 and n == len(events) and db["restore_pending"] is None and (db["last_restore"] or {}).get("ok") is True, f"{n} events, started in {took:.1f} s")
        st, d = admin.json("GET", "/v1/admin/settings")
        check("settings and counters survive a restart", d["settings"]["retention_days"] == 45 and me["today"]["images"] > 0, json.dumps(me["today"]))
        wrong = Description(admin.json("GET", "/v1/openapi.json")[1]).compare(server.notes)
        check("every answer is as /v1/openapi.json says", not wrong, "; ".join(wrong[:12]) or f"{len(server.notes)} answers")
    finally:
        server.stop()
        receiver.shutdown()
        server.log.close()
        failed = [r for r in RESULTS if not r[1]]
        print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed in {time.time() - t_all:.0f} s; server log: {server.log.name}")
        if not a.keep and not failed and sys.exc_info()[0] is None:
            shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
