"""ANPR API in Python: read one picture, or follow the running video of a camera.

    pip install requests                 (and opencv-python for video files and rtsp://)
    set ANPR_URL and ANPR_KEY, then:

    python detect_and_live.py me
    python detect_and_live.py detect car.jpg
    python detect_and_live.py live gate-1 folder-with-jpegs
    python detect_and_live.py live gate-1 video.mp4        (or rtsp://...)
"""
import base64
import os
import sys
import threading
import time

import requests

BASE = os.environ.get("ANPR_URL", "http://127.0.0.1:8090").rstrip("/")
KEY = os.environ.get("ANPR_KEY", "")
FPS = 5                                  # pictures per second and camera: 4 to 10

http = requests.Session()                # keeps the connection open; use one per camera thread
http.headers["X-API-Key"] = KEY


class ApiError(Exception):
    def __init__(self, status, code, message, retry_after):
        super().__init__(f"HTTP {status} {code}: {message}")
        self.status, self.code, self.retry_after = status, code, retry_after


def call(method, path, **kwargs):
    """One call; returns the JSON answer or raises ApiError."""
    r = http.request(method, BASE + path, timeout=30, **kwargs)
    try:
        answer = r.json()
    except ValueError:                   # not from the API, e.g. the error page of a proxy
        answer = {}
    if r.ok and answer.get("ok"):
        return answer
    error = answer.get("error") or {"code": "no_json", "message": "not an answer of the API"}
    wait = r.headers.get("Retry-After", "")
    raise ApiError(r.status_code, error["code"], error["message"], int(wait) if wait.isdigit() else None)


def detect(path):
    """Reads the plates in one picture."""
    with open(path, "rb") as f:
        picture = base64.b64encode(f.read()).decode()
    return call("POST", "/v1/detect", json={"image_base64": picture, "detail": False})["results"]


class LiveCamera:
    """Sends the pictures of one camera; store(event) is called once for every vehicle."""

    def __init__(self, camera_id, store, last_seq=None):
        self.camera_id, self.store = camera_id, store
        self.last_seq = last_seq         # highest "seq" you have stored for this camera
        self.missed = last_seq is not None   # there may be events you have not got yet
        self.failures = 0

    def send(self, jpeg, ts_ms):
        """Sends one picture. None = it failed; go on with the newest picture, not this one."""
        try:
            if self.last_seq is None:    # first start: only what happens from now on
                newest = call("GET", "/v1/events", params={"camera_id": self.camera_id, "limit": 1})["events"]
                self.last_seq = newest[0]["seq"] if newest else 0
            answer = call("POST", "/v1/live", json={
                "camera_id": self.camera_id, "ts_ms": ts_ms, "image_base64": base64.b64encode(jpeg).decode()})
            if self.missed or answer["frame"] == 1:   # 1: the camera or the server has started anew
                self.catch_up()
            self.keep(answer["events"])
            self.missed, self.failures = False, 0
            return answer
        except ApiError as e:
            if e.code == "invalid_image":   # this picture cannot be used, the next one can
                print("picture skipped:", e)
                return None
            if e.status != 429 and e.status < 500:
                raise                    # wrong key, wrong request: waiting does not help
            reason, wait = e, e.retry_after
        except requests.RequestException as e:
            reason, wait = e, None       # no connection, or it broke
        self.missed = True
        self.failures += 1
        wait = wait or min(2 ** self.failures, 30)
        print(f"waiting {wait} s: {reason}")
        time.sleep(wait)
        return None

    def keep(self, events):
        for event in sorted(events, key=lambda e: e["seq"]):
            if event["seq"] > self.last_seq:     # not stored yet
                self.store(event)
                self.last_seq = event["seq"]

    def catch_up(self):
        """Fetches the events of answers that never arrived."""
        while True:
            page = call("GET", "/v1/events", params={"camera_id": self.camera_id, "after": self.last_seq})["events"]
            if not page:
                return
            self.keep(page)

    def finish(self):
        """Ends the live camera now instead of 60 s after the last picture."""
        try:
            call("DELETE", f"/v1/live/{self.camera_id}")
        except ApiError as e:
            if e.status != 404:          # 404: it has ended already
                raise
        self.catch_up()


def pictures(source):
    """Yields (jpeg, ts_ms) from a folder of JPEGs, a video file or a network camera."""
    if os.path.isdir(source):
        for name in sorted(os.listdir(source)):
            if name.lower().endswith((".jpg", ".jpeg")):
                started = time.time()
                with open(os.path.join(source, name), "rb") as f:
                    yield f.read(), int(started * 1000)
                time.sleep(max(0, 1 / FPS - (time.time() - started)))
        return

    import cv2                           # pip install opencv-python
    video = cv2.VideoCapture(source)
    if not video.isOpened():
        sys.exit(f"cannot open {source}")

    def jpeg(frame):
        return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()

    if "://" not in source:              # a file: every n-th frame, with its time in the video
        start, rate = time.time() * 1000, video.get(cv2.CAP_PROP_FPS) or 25
        step, n = max(1, round(rate / FPS)), 0
        while video.grab():
            if n % step == 0:
                ok, frame = video.retrieve()
                if ok:
                    yield jpeg(frame), int(start + n * 1000 / rate)
            n += 1
        return

    newest = {}                          # a camera: always the newest frame, never a queue

    def read():
        while True:
            ok, frame = video.read()
            if not ok:
                break                    # the stream ended; a real program opens it again here
            newest["frame"] = (frame, int(time.time() * 1000))
        newest["end"] = True

    threading.Thread(target=read, daemon=True).start()
    while "end" not in newest:
        started = time.time()
        item = newest.pop("frame", None)
        if item:
            yield jpeg(item[0]), item[1]
        time.sleep(max(0.005, 1 / FPS - (time.time() - started)))


def store(event):
    """Here you write to your database; make event["id"] the unique key."""
    print("EVENT", event["id"], event["ts"], event["camera_id"], event["plate_text"], event["plate_status"],
          event["vehicle_type"])


def main(args):
    if args == ["me"]:
        me = call("GET", "/v1/me")
        print(me["role"], me["company"], me["limits"])
    elif len(args) == 2 and args[0] == "detect":
        for r in detect(args[1]):
            print(r["status"], r["plate"], r["confidence"], r["vehicle"], r["color"], r["plate_box"])
    elif len(args) == 3 and args[0] == "live":
        camera = LiveCamera(args[1], store)
        for jpeg, ts_ms in pictures(args[2]):
            answer = camera.send(jpeg, ts_ms)
            if answer:                   # draw these boxes over the picture
                print(answer["frame"], [(r["track_id"], r["plate"], r["status"]) for r in answer["results"]])
        camera.finish()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (ApiError, requests.RequestException) as e:
        sys.exit(f"failed: {e}")
