"""End-to-end check of a built `anpr` binary (no third-party Python packages).

Starts the server on a free port with a temporary data dir, a video-file camera and a
local webhook receiver, then exercises the HTTP API the way an integrator would and
prints a PASS/FAIL line per check. Exit code 1 if anything failed.

  python anpr-rs/tools/e2e_check.py --binary anpr-rs/target/release/anpr.exe \
      --video clip.mp4 --image frame.jpg --models models [--keep]

Model files expected in --models: the ones named in --detector/--ocr/--verifier.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import http.server
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = ""):
    RESULTS.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Api:
    def __init__(self, base: str, key: str):
        self.base, self.key = base, key

    def req(self, method: str, path: str, body=None, headers=None, raw: bytes | None = None, ctype=None, key=True, timeout=120):
        h = dict(headers or {})
        if key:
            h["X-API-Key"] = self.key
        data = raw
        if body is not None:
            data = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        elif ctype:
            h["Content-Type"] = ctype
        r = urllib.request.Request(self.base + path, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(r, timeout=timeout) as resp:
                return resp.status, resp.read(), dict(resp.headers)
        except urllib.error.HTTPError as e:
            return e.code, e.read(), dict(e.headers)

    def json(self, method: str, path: str, **kw):
        st, b, _ = self.req(method, path, **kw)
        try:
            return st, json.loads(b or b"null")
        except json.JSONDecodeError:
            return st, {"_raw": b[:200].decode(errors="replace")}


def multipart(field: str, filename: str, data: bytes, extra: dict | None = None):
    b = uuid.uuid4().hex
    parts = []
    for k, v in (extra or {}).items():
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
                 f"Content-Type: image/jpeg\r\n\r\n".encode() + data + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


def start_webhook_receiver(secret: str):
    got: list[dict] = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            ts = self.headers.get("X-ANPR-Timestamp", "")
            sig = self.headers.get("X-ANPR-Signature", "")
            want = "sha256=" + hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
            got.append({"event": self.headers.get("X-ANPR-Event"), "sig_ok": hmac.compare_digest(sig, want), "body": body})
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, got


def sse_listener(url: str, seconds: float, out: list):
    def run():
        try:
            with urllib.request.urlopen(url, timeout=seconds + 30) as r:
                end = time.time() + seconds
                kind = None
                while time.time() < end:
                    line = r.readline().decode(errors="replace").rstrip("\n")
                    if line.startswith("event:"):
                        kind = line[6:].strip()
                    elif line.startswith("data:") and kind:
                        out.append((kind, line[5:].strip()))
                        kind = None
        except Exception as e:  # noqa: BLE001 - report, do not crash the checker
            out.append(("error", str(e)))

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--detector", default="plate_dfine_s.onnx")
    ap.add_argument("--typer", default="person_dfine_s.onnx")
    ap.add_argument("--vehicle-detector", default="", help="stage-1 vehicle model for vehicle_first (e.g. vehicle_dfine_s.onnx); empty = detector/typer vehicles")
    ap.add_argument("--mode", default="vehicle_first", choices=["vehicle_first", "full_frame"])
    ap.add_argument("--ocr", default="plate_ocr_lite.onnx")
    ap.add_argument("--verifier", default="plate_verifier.onnx")
    ap.add_argument("--watch-seconds", type=float, default=40)
    ap.add_argument("--keep", action="store_true", help="keep the temporary data dir")
    a = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="anpr_e2e_")
    port, key, secret = free_port(), "e2e-key-" + uuid.uuid4().hex[:16], "whsecret"
    hook_srv, hooks = start_webhook_receiver(secret)
    m = lambda n: os.path.join(os.path.abspath(a.models), n).replace("\\", "/") if n else ""  # noqa: E731
    cfg = f"""
[server]
host = "127.0.0.1"
port = {port}
[auth]
api_keys = ["{key}"]
[engine]
device = "cpu"
[models]
detector = "{m(a.detector)}"
vehicle_typer = "{m(a.typer) if a.typer != '-' else ''}"
vehicle_detector = "{m(a.vehicle_detector)}"
ocr = "{m(a.ocr)}"
verifier = "{m(a.verifier)}"
[detect]
mode = "{a.mode}"
[storage]
data_dir = "{os.path.join(tmp, 'data').replace(os.sep, '/')}"
[stream]
fps = 5.0
[[webhooks]]
url = "http://127.0.0.1:{hook_srv.server_address[1]}/hook"
secret = "{secret}"
events = ["plate", "alert", "vehicle", "test"]
[[cameras]]
id = "clip"
name = "Test clip"
url = "{os.path.abspath(a.video).replace(os.sep, '/')}"
loop_file = true
realtime = true
"""
    cfg_path = os.path.join(tmp, "anpr.toml")
    open(cfg_path, "w", encoding="utf-8").write(cfg)
    log = open(os.path.join(tmp, "server.log"), "w", encoding="utf-8")
    proc = subprocess.Popen([os.path.abspath(a.binary), "-c", cfg_path, "serve"], stdout=log, stderr=subprocess.STDOUT)
    api = Api(f"http://127.0.0.1:{port}", key)
    try:
        t0 = time.time()
        while time.time() - t0 < 120:
            try:
                st, _, _ = api.req("GET", "/v1/health", key=False, timeout=3)
                if st == 200:
                    break
            except OSError:
                time.sleep(0.5)
        check("server starts and /v1/health answers", time.time() - t0 < 120, f"{time.time() - t0:.1f}s")
        st, _ = api.json("GET", "/v1/cameras", key=False)
        check("auth required", st == 401, f"status {st}")

        # --- live camera from the video file
        events_sse: list = []
        listener = sse_listener(f"{api.base}/v1/events/stream?api_key={key}", a.watch_seconds, events_sse)
        st, cams = api.json("GET", "/v1/cameras")
        cam = (cams.get("cameras") or [{}])[0] if isinstance(cams, dict) else {}
        check("config camera registered", st == 200 and cam.get("id") == "clip", json.dumps(cam.get("status"))[:160])
        check("camera url is masked/plain path", "url" in cam)
        time.sleep(8)
        st, b, h = api.req("GET", "/v1/cameras/clip/frame.jpg")
        check("live preview frame.jpg", st == 200 and b[:2] == b"\xff\xd8", f"status {st}, {len(b)} bytes")
        try:
            with urllib.request.urlopen(f"{api.base}/v1/cameras/clip/mjpeg?api_key={key}&fps=2", timeout=15) as r:
                head = r.read(4096)
                ctype = r.headers.get("Content-Type", "")
            check("MJPEG preview stream", "multipart/x-mixed-replace" in ctype and b"--frame" in head and b"\xff\xd8" in head, ctype)
        except Exception as e:  # noqa: BLE001
            check("MJPEG preview stream", False, str(e))
        listener.join(a.watch_seconds + 35)
        kinds = {}
        for k, _ in events_sse:
            kinds[k] = kinds.get(k, 0) + 1
        check("SSE stream delivers events", any(k in kinds for k in ("plate", "vehicle", "camera")), json.dumps(kinds))
        st, ev = api.json("GET", "/v1/events?limit=200")
        evs = ev.get("events", []) if isinstance(ev, dict) else []
        statuses = {}
        for e in evs:
            statuses[e.get("plate_status")] = statuses.get(e.get("plate_status"), 0) + 1
        check("events stored", st == 200 and len(evs) > 0, f"{len(evs)} events, plate_status {statuses}")
        confirmed = [e for e in evs if e.get("plate_status") == "confirmed"]
        for e in confirmed[:3]:
            print("   confirmed:", e.get("plate_text"), e.get("vehicle_type"), e.get("vehicle_color"), e.get("votes"), "/", e.get("reads"))
        media = [e.get("full_image_url") or e.get("annotated_image_url") for e in evs if e.get("full_image_url") or e.get("annotated_image_url")]
        if media:
            u = media[0]
            path = u[u.index("/media/"):] if "/media/" in u else u
            st, b, h = api.req("GET", path)
            check("evidence image served", st == 200 and b[:2] == b"\xff\xd8", f"{path} -> {st}")
            st, b, h = api.req("GET", "/media/../anpr.toml")
            check("media path traversal blocked", st in (400, 404), f"status {st}")
        else:
            check("evidence image served", False, "no event carried an image url")
        if evs:
            st, one = api.json("GET", f"/v1/events/{evs[0]['id']}")
            check("event by id", st == 200 and one.get("event", {}).get("id") == evs[0]["id"])

        # --- single image API
        img = open(a.image, "rb").read()
        body, ct = multipart("image", "frame.jpg", img)
        st, d = api.json("POST", "/v1/detect", raw=body, ctype=ct)
        sc = d.get("scene", {}) if isinstance(d, dict) else {}
        check("POST /v1/detect multipart", st == 200 and "plates" in sc,
              f"plates {[(p.get('plate_text'), p.get('read_status')) for p in sc.get('plates', [])]} "
              f"vehicles {[(v.get('vehicle_type'), v.get('vehicle_color_name')) for v in sc.get('vehicles', [])]} {d.get('timing_ms')}")
        if a.mode == "vehicle_first":
            # every plate belongs to a detected vehicle with a box (no "plate_only" placeholder vehicles)
            owners = [v for v in sc.get("vehicles", []) if v.get("plates")]
            check("vehicle_first: every plate sits on a detected vehicle",
                  all(v.get("vehicle_bbox") and v.get("vehicle_type_source") != "plate_only" for v in owners),
                  f"{sum(len(v['plates']) for v in owners)} plates on {len(owners)} vehicles")
        b64 = base64.b64encode(img).decode()
        st, d = api.json("POST", "/v1/detect", body={"image_base64": b64, "detect_mode": "full_frame"})
        t = (d.get("scene", {}) if isinstance(d, dict) else {}).get("timings_ms", {})
        check("per-request detect_mode=full_frame (no vehicle stage)",
              st == 200 and t.get("vehicle_ms", -1) == 0 and t.get("plate_ms", -1) == 0, f"status {st}, timings {t}")
        st, d = api.json("POST", "/v1/detect", body={"image_base64": b64, "detect_mode": "vehicle_first"})
        t = (d.get("scene", {}) if isinstance(d, dict) else {}).get("timings_ms", {})
        check("per-request detect_mode=vehicle_first (two stages timed)",
              st == 200 and t.get("vehicle_ms", 0) > 0, f"status {st}, timings {t}")
        st, d = api.json("POST", "/v1/detect", body={"image_base64": b64, "detect_mode": "plates_only"})
        check("unknown detect_mode -> 400", st == 400, f"status {st}")
        st, d = api.json("POST", "/v1/detect", raw=b"not an image", ctype="image/jpeg")
        check("bad image -> 422", st == 422, f"status {st}")
        st, d = api.json("POST", "/v1/detect", body={"image_url": f"http://127.0.0.1:{port}/v1/health"})
        check("image_url to localhost blocked (SSRF)", st == 403, f"status {st}")

        # --- camera CRUD
        st, d = api.json("POST", "/v1/cameras", body={"id": "cam2", "url": "rtsp://user:secret@10.255.255.1:554/x", "enabled": False})
        check("create camera", st == 201, f"status {st}")
        check("credentials masked in response", "secret" not in json.dumps(d), json.dumps(d.get("camera", {}).get("url")))
        st, d = api.json("PATCH", "/v1/cameras/cam2", body={"name": "Gate 2"})
        check("patch camera", st == 200 and d.get("camera", {}).get("name") == "Gate 2", f"status {st}")
        st, d = api.json("PATCH", "/v1/cameras/cam2", body={"detect_mode": "full_frame"})
        check("per-camera detect_mode", st == 200 and d.get("camera", {}).get("detect_mode") == "full_frame", f"status {st}")
        st, d = api.json("PATCH", "/v1/cameras/cam2", body={"detect_mode": "plates_only"})
        check("unknown camera detect_mode -> 422", st == 422, f"status {st}")
        st, d = api.json("POST", "/v1/cameras", body={"id": "cam2", "url": "rtsp://x/y"})
        check("duplicate camera -> 409", st == 409, f"status {st}")
        st, d = api.json("DELETE", "/v1/cameras/cam2")
        check("delete camera", st == 200, f"status {st}")
        st, d = api.json("GET", "/v1/cameras/cam2")
        check("deleted camera -> 404", st == 404, f"status {st}")

        # --- watchlist + webhooks
        st, d = api.json("POST", "/v1/watchlist", body={"plate": "KA 05 MN 1234", "label": "test", "list": "blacklist"})
        wid = d.get("entry", {}).get("id") if isinstance(d, dict) else None
        check("watchlist add (normalised)", st == 201 and d.get("entry", {}).get("plate") == "KA05MN1234", f"status {st}")
        st, d = api.json("GET", "/v1/watchlist")
        check("watchlist list", st == 200 and any(e.get("id") == wid for e in d.get("entries", [])))
        st, d = api.json("DELETE", f"/v1/watchlist/{wid}")
        check("watchlist remove", st == 200, f"status {st}")
        st, d = api.json("POST", "/v1/webhooks/test")
        time.sleep(4)
        test_hooks = [x for x in hooks if x["event"] == "test"]
        check("webhook delivered", len(test_hooks) > 0, f"{len(hooks)} deliveries")
        check("webhook HMAC signature valid", bool(test_hooks) and all(x["sig_ok"] for x in test_hooks))
        st, d = api.json("GET", "/v1/stats")
        check("stats", st == 200 and isinstance(d, dict) and d.get("ok"), f"status {st}")
        st, b, h = api.req("GET", "/metrics")
        check("prometheus metrics", st == 200 and b"anpr_frames_total" in b, f"status {st}")
        st, b, h = api.req("GET", "/", key=False)
        check("dashboard served", st == 200 and b"<html" in b[:500].lower(), f"{len(b)} bytes")
    finally:
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
        hook_srv.shutdown()
        log.close()
        failed = [r for r in RESULTS if not r[1]]
        print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed; server log: {os.path.join(tmp, 'server.log')}")
        if not a.keep and not failed:
            shutil.rmtree(tmp, ignore_errors=True)
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
