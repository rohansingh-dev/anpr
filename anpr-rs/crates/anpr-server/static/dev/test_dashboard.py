#!/usr/bin/env python3
"""Browser tests for the operator console (../index.html), run against the mock API (mock_server.py).

    cd crates/anpr-server/static/dev
    python -m unittest -v test_dashboard

Needs Python 3.10+, playwright (pip install playwright && python -m playwright install chromium) and
numpy + opencv-python (synthetic camera frames and test photos). When Playwright's own Chromium build is
missing, an older downloaded build or the installed Chrome / Edge is used; ANPR_TEST_BROWSER=<path to a
Chromium executable> picks one explicitly. Every test starts its own mock server on 127.0.0.1 (random port)
and drives a headless browser with a throw-away profile and the GPU disabled; nothing leaves the machine.
The mock reproduces anpr-server's response shapes and quirks (see its module docstring), so these tests
cover what the console will meet in production, including the cases found in review:

* a whitelist hit (sent as SSE `alert` by the server) must not sound the blacklist alarm;
* /v1/stats nests its aggregates under `stats`;
* two console tabs over plain HTTP/1.1 must not use up the browser's six connections per server;
* a slow detection must never be shown for a different photo.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from urllib.parse import parse_qs

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mock_server as mock  # noqa: E402

try:
    from playwright.sync_api import expect, sync_playwright
except ImportError:  # pragma: no cover - reported as a skip
    expect = sync_playwright = None

INDEX = Path(__file__).resolve().parent.parent / "index.html"
KEY = "devkey"

# A stand-in for the Web Audio API that counts the tones the console plays (4 = blacklist alarm, 2 = watch).
FAKE_AUDIO = """
(() => {
  window.__tones = 0;
  class FakeAudioContext {
    constructor() { this.state = 'running'; this.currentTime = 0; this.destination = {}; }
    resume() { this.state = 'running'; return Promise.resolve(); }
    createOscillator() { window.__tones++; return { type: 'sine', frequency: { value: 0 }, connect() {}, start() {}, stop() {} }; }
    createGain() { return { gain: { setValueAtTime() {}, exponentialRampToValueAtTime() {} }, connect() {} }; }
  }
  window.AudioContext = FakeAudioContext;
  window.webkitAudioContext = FakeAudioContext;
})();
"""

_PW = None
_BROWSER = None
_SKIP: str | None = None


def _browser_candidates() -> list[dict]:
    """Launch options to try, best first: $ANPR_TEST_BROWSER, Playwright's own build, any other Chromium build
    Playwright downloaded earlier (the package may be newer than its browsers), then installed Chrome / Edge.
    Each one runs headless with a throw-away profile."""
    out: list[dict] = []
    explicit = os.environ.get("ANPR_TEST_BROWSER")
    if explicit:
        out.append({"executable_path": explicit})
    out.append({})
    root = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ms-playwright")
    builds = sorted(root.glob("chromium_headless_shell-*/*/chrome-headless-shell*"), reverse=True) + sorted(root.glob("chromium-*/*/chrome.exe"), reverse=True) \
        + sorted(root.glob("chromium-*/*/chrome"), reverse=True)
    out += [{"executable_path": str(p)} for p in builds if p.is_file()]
    out += [{"channel": "chrome"}, {"channel": "msedge"}]
    return out


def setUpModule() -> None:  # noqa: N802 - unittest hook
    global _PW, _BROWSER, _SKIP
    if sync_playwright is None:
        _SKIP = "playwright is not installed (pip install playwright && python -m playwright install chromium)"
        return
    _PW = sync_playwright().start()
    problems = []
    for opts in _browser_candidates():
        try:
            _BROWSER = _PW.chromium.launch(headless=True, args=["--disable-gpu"], **opts)
            break
        except Exception as exc:  # not installed, wrong version, sandbox restrictions...
            problems.append(f"{opts or 'default'}: {str(exc).splitlines()[0]}")
    if _BROWSER is None:
        _SKIP = "no Chromium-based browser could be started: " + "; ".join(problems)
        _PW.stop()
        _PW = None
        return
    expect.set_options(timeout=10_000)


def tearDownModule() -> None:  # noqa: N802 - unittest hook
    if _BROWSER is not None:
        _BROWSER.close()
    if _PW is not None:
        _PW.stop()


class ConsoleCase(unittest.TestCase):
    """One mock server and one browser context per test."""

    history = 40               # stored events the mock starts with
    key: str | None = KEY      # key the mock accepts (None: auth disabled)
    stored_key = True          # start signed in (False: through the sign-in screen)
    prefix = ""                # reverse-proxy sub-path to serve under
    context_options: dict = {}

    def setUp(self) -> None:
        if _SKIP:
            self.skipTest(_SKIP)
        self.errors: list[str] = []
        self.state = mock.MockState(history=self.history)
        self.state.sse_ping_s = 0.5  # the mock notices closed streams on its next write
        self.state.detect_delay = 0.05
        self.state.snapshot_delay = 0.05
        self.server, _, self.base = mock.start(key=self.key, prefix=self.prefix, state=self.state)
        self.addCleanup(mock.stop, self.server, self.state)
        opts = {"viewport": {"width": 1920, "height": 1600}, "locale": "en-US", **self.context_options}
        self.context = _BROWSER.new_context(**opts)
        self.addCleanup(self.context.close)  # runs before mock.stop (cleanups are LIFO)
        self.context.add_init_script(script=FAKE_AUDIO)
        if self.stored_key and self.key:
            self.context.add_init_script(script=f"try {{ localStorage.setItem('anpr.apiKey', {json.dumps(self.key)}); }} catch (e) {{}}")

    def tearDown(self) -> None:
        if self.errors:
            self.fail("uncaught errors in the console: " + " | ".join(self.errors))

    # ---------------------------------------------------------------- helpers
    def new_page(self):
        page = self.context.new_page()
        page.on("pageerror", lambda exc: self.errors.append(str(exc)))
        return page

    def open(self, view: str = "live"):
        page = self.new_page()
        page.goto(self.base + "#" + view)
        expect(page.locator("#shell")).to_be_visible()
        return page

    @staticmethod
    def wait_live(page) -> None:
        expect(page.locator("#conn")).to_have_class(re.compile(r"\bis-live\b"))

    @staticmethod
    def wait_until(cond, timeout: float = 10.0, what: str = "condition"):
        end = time.monotonic() + timeout
        while True:
            value = cond()
            if value:
                return value
            if time.monotonic() > end:
                raise AssertionError(f"timed out after {timeout} s waiting for: {what}")
            time.sleep(0.05)

    def requests(self, path: str) -> list[dict]:
        return [r for r in list(self.state.requests) if r["path"] == path]

    def sent_on_stream(self, kind: str, event_id: str) -> bool:
        with self.state.lock:
            return any(k == kind and p.get("id") == event_id for _, k, _, p in self.state.stream)


class AlertTests(ConsoleCase):
    """Finding 1: anpr-server publishes SSE `alert` for EVERY watchlist hit of a confirmed read."""

    def live_page(self):
        page = self.open("live")
        self.wait_live(page)
        page.keyboard.press("Shift")  # a user gesture: browsers only run audio after one
        self.assertEqual(page.evaluate("window.__tones"), 0)
        return page

    def test_whitelist_hit_raises_no_alarm(self):
        page = self.live_page()
        ev = self.state.add_event("gate1", mock.WHITELISTED, "confirmed")
        self.assertTrue(self.sent_on_stream("alert", ev["id"]), "the server sends `alert` for whitelist hits too")
        row = page.locator(f'#feed-list li[data-id="{ev["id"]}"] button.read')
        expect(row).to_be_visible()
        expect(row).to_have_attribute("aria-label", re.compile("whitelist match"))
        page.wait_for_timeout(500)  # let the `alert` message that follows `plate` arrive
        expect(page.locator("#alerts")).to_be_hidden()
        self.assertNotIn("lv-alert", row.get_attribute("class") or "")
        self.assertEqual(page.evaluate("window.__tones"), 0)
        self.assertFalse(page.title().startswith("("), page.title())

    def test_blacklist_hit_raises_one_audible_sticky_alarm(self):
        page = self.live_page()
        ev = self.state.add_event("gate1", mock.BLACKLISTED, "confirmed")
        alert = page.locator(f'#alerts .alert-row.lv-alert[data-id="{ev["id"]}"]')
        expect(alert).to_be_visible()
        expect(page.locator(f'#feed-list li[data-id="{ev["id"]}"] button.read.lv-alert')).to_be_visible()
        self.wait_until(lambda: page.evaluate("window.__tones") == 4, what="the four-tone alarm")
        self.assertTrue(page.title().startswith("(1) "), page.title())
        page.wait_for_timeout(500)
        self.assertEqual(page.evaluate("window.__tones"), 4, "the `alert` that follows `plate` must not sound again")
        alert.get_by_role("button", name="Acknowledge").click()
        expect(page.locator("#alerts")).to_be_hidden()

    def test_unconfirmed_read_raises_no_alarm_and_is_marked(self):
        page = self.live_page()
        ev = self.state.add_event("gate1", mock.BLACKLISTED, "unconfirmed")
        self.assertTrue(self.sent_on_stream("vehicle", ev["id"]))
        row = page.locator(f'#feed-list li[data-id="{ev["id"]}"] button.read')
        expect(row).to_contain_text("Unconfirmed")
        expect(row).to_have_attribute("aria-label", re.compile("unconfirmed"))
        page.wait_for_timeout(400)
        expect(page.locator("#alerts")).to_be_hidden()
        self.assertEqual(page.evaluate("window.__tones"), 0)


class StatsTests(ConsoleCase):
    """Finding 2: /v1/stats answers {ok, from_ms, to_ms, stats: {...}}."""

    history = 300

    @staticmethod
    def kpis(page) -> dict[str, str]:
        expect(page.locator("#sys-kpis .kpi").first).to_be_visible()
        return {t.locator(".kpi-label").text_content(): t.locator(".kpi-value").text_content() for t in page.locator("#sys-kpis .kpi").all()}

    def test_nested_stats_envelope_fills_kpis_and_charts(self):
        page = self.open("system")
        kpis = self.kpis(page)
        q = parse_qs(self.requests("/v1/stats")[-1]["query"])
        want = self.state.stats(int(q["from"][0]), int(q["to"][0]))
        self.assertGreater(want["totals"]["events"], 0)
        self.assertEqual(kpis["Vehicle events"], f'{want["totals"]["events"]:,}')
        self.assertEqual(kpis["Unique plates"], f'{want["totals"]["unique_plates"]:,}')
        self.assertIn("Plate read rate", kpis)
        expect(page.locator("#chart-hour g.bar")).to_have_count(24)
        expect(page.locator("#chart-type g.bar")).to_have_count(len(want["by_type"]))
        expect(page.locator("#chart-camera g.bar")).to_have_count(len(want["by_camera"]))

    def test_flat_stats_envelope_is_still_read(self):
        self.state.stats_override = {"ok": True, "totals": {"events": 77, "plates": 70}, "by_type": {"car": 50, "bus": 27},
                                     "by_camera": {"gate1": 77}, "by_hour": [{"hour": 9, "count": 77}], "read_rate": 0.9}
        page = self.open("system")
        kpis = self.kpis(page)
        self.assertEqual(kpis["Vehicle events"], "77")
        self.assertEqual(kpis["Plate read rate"], "90.0%")
        expect(page.locator("#chart-type g.bar")).to_have_count(2)


class HourOfDayTests(ConsoleCase):
    """SPEC leaves the time basis of hour-of-day buckets open: read as UTC unless the server says otherwise."""

    context_options = {"timezone_id": "Asia/Kolkata"}  # UTC+05:30: also checks half-hour zones

    def override(self, **extra) -> None:
        by_hour = [{"hour": hr, "count": 10 if hr == 0 else 0} for hr in range(24)]
        self.state.stats_override = {"ok": True, "from_ms": 0, "to_ms": 1, "stats": {"totals": {"events": 10}, "by_hour": by_hour, **extra}}

    def test_utc_buckets_are_shown_in_local_time(self):
        self.override()
        page = self.open("system")
        expect(page.locator('#chart-hour g.bar[aria-label="05:30 to 06:30: 10 reads"]')).to_have_count(1)
        expect(page.locator("#chart-hour g.bar").first).to_have_attribute("aria-label", "00:30 to 01:30: 0 reads")
        expect(page.locator("#chart-hour-sub")).to_contain_text("UTC+05:30")

    def test_server_time_zone_hint_is_honoured(self):
        self.override(by_hour_tz="Asia/Kolkata")
        page = self.open("system")
        expect(page.locator('#chart-hour g.bar[aria-label="00:00 to 01:00: 10 reads"]')).to_have_count(1)


class TwoTabTests(ConsoleCase):
    """Finding 3: over HTTP/1.1 a browser opens about 6 connections per server, shared by all of its tabs."""

    def setUp(self) -> None:
        super().setUp()
        for cid in ("yard", "dock"):  # four streaming cameras: each tab alone would want three videos
            self.state.cameras[cid] = {"spec": mock.camera_spec(cid, cid.title(), f"rtsp://10.0.0.9/{cid}"),
                                       "state": "streaming", "frames": 10, "created_ms": mock.now_ms()}

    @staticmethod
    def videos(page) -> int:
        return page.locator('#tiles img.tile-img[src*="/mjpeg"]').count()

    @staticmethod
    def api_ms(page) -> float:
        return page.evaluate("""async (key) => {
          const t = performance.now();
          try {
            const r = await fetch('v1/cameras', { headers: { 'X-API-Key': key }, cache: 'no-store', signal: AbortSignal.timeout(8000) });
            await r.json();
            return performance.now() - t;
          } catch (e) { return -1; }
        }""", KEY)

    def test_two_live_tabs_share_one_event_stream_and_the_video_budget(self):
        a = self.open("live")
        self.wait_live(a)
        b = self.open("live")
        self.wait_live(b)
        st = self.state
        self.wait_until(lambda: st.active["sse"] == 1 and st.active["mjpeg"] == 3 and self.videos(a) + self.videos(b) == 3,
                        what="one event stream and three videos for the whole browser")
        a.wait_for_timeout(2500)  # still true after a few heartbeats
        self.assertEqual(st.active["sse"], 1)
        self.assertLessEqual(st.active["mjpeg"], 3)
        self.assertEqual(self.videos(a) + self.videos(b), 3)
        self.assertGreaterEqual(min(self.videos(a), self.videos(b)), 1, "both tabs show some live video")
        for p in (a, b):
            ms = self.api_ms(p)
            self.assertTrue(0 <= ms < 3000, f"an API call took {ms:.0f} ms (-1: no answer)")

        tabs = [(p, p.get_attribute("#conn", "data-role")) for p in (a, b)]
        self.assertEqual(sorted(r for _, r in tabs), ["follower", "leader"])
        ev = st.add_event("parking", "KA01AB1234", "confirmed")
        for p in (a, b):  # the follower gets the leader's stream
            expect(p.locator(f'#feed-list li[data-id="{ev["id"]}"]')).to_be_visible()

        leader = next(p for p, r in tabs if r == "leader")
        other = next(p for p, r in tabs if r != "leader")
        opened = len(self.requests("/v1/events/stream"))
        leader.close(run_before_unload=True)
        expect(other.locator("#conn")).to_have_attribute("data-role", "leader")
        self.wait_live(other)
        self.wait_until(lambda: len(self.requests("/v1/events/stream")) > opened and st.active["sse"] == 1,
                        what="the remaining tab holding the only event stream")
        ev2 = st.add_event("parking", "KA01AB5678", "confirmed")
        expect(other.locator(f'#feed-list li[data-id="{ev2["id"]}"]')).to_be_visible()
        self.wait_until(lambda: st.active["mjpeg"] == 3 and self.videos(other) == 3, what="the whole video budget for the remaining tab")


@unittest.skipUnless(mock.cv2 is not None, "needs numpy + opencv-python")
class DetectTests(ConsoleCase):
    """Finding 4: an answer must only ever be shown for the photo it describes."""

    @staticmethod
    def photo(w: int, h: int) -> dict:
        ok, buf = mock.cv2.imencode(".jpg", mock.np.full((h, w, 3), 90, mock.np.uint8))
        assert ok
        return {"name": f"photo-{w}x{h}.jpg", "mimeType": "image/jpeg", "buffer": buf.tobytes()}

    @staticmethod
    def shown_width(page):
        text = page.locator("#d-json").text_content() or ""
        return json.loads(text)["scene"]["image"]["width"] if text.strip() else None

    def test_newer_photo_wins_over_a_slower_older_request(self):
        self.state.detect_delay = 1.2
        page = self.open("detect")
        page.set_input_files("#d-file", files=[self.photo(640, 360)])
        self.wait_until(lambda: len(self.requests("/v1/detect")) == 1, what="the first upload")
        page.set_input_files("#d-file", files=[self.photo(800, 600)])
        self.wait_until(lambda: self.shown_width(page) == 800, what="the result for the second photo")
        page.wait_for_timeout(1500)  # the first request's answer is due by now
        self.assertEqual(self.shown_width(page), 800)
        expect(page.locator("#d-run")).to_have_attribute("aria-busy", "false")
        self.assertEqual(len(self.requests("/v1/detect")), 2)

    def test_new_image_during_a_request_discards_its_answer(self):
        self.state.detect_delay = 1.0
        page = self.open("detect")
        page.set_input_files("#d-file", files=[self.photo(640, 360)])
        self.wait_until(lambda: len(self.requests("/v1/detect")) == 1, what="the upload")
        page.click("#d-new")
        page.wait_for_timeout(1800)
        expect(page.locator("#d-result")).to_be_hidden()
        expect(page.locator("#d-drop")).to_be_visible()
        self.assertEqual(page.locator("#d-json").text_content(), "")
        self.assertEqual(page.locator("#d-summary").inner_html(), "")


class ShortHistoryTests(ConsoleCase):
    history = 30

    def test_short_page_ends_the_list_even_with_a_cursor(self):
        self.state.next_before_mode = "always"  # cursor on every non-empty page, as some server builds do
        page = self.open("events")
        expect(page.locator("#ev-body tr[data-i]")).to_have_count(30)
        page.wait_for_timeout(300)
        expect(page.locator("#ev-more")).to_be_hidden()


class PagingTests(ConsoleCase):
    history = 60

    def test_full_page_offers_more_and_a_short_one_ends(self):
        page = self.open("events")
        expect(page.locator("#ev-body tr[data-i]")).to_have_count(50)
        expect(page.locator("#ev-more")).to_be_visible()
        page.click("#ev-more")
        expect(page.locator("#ev-body tr[data-i]")).to_have_count(60)
        expect(page.locator("#ev-more")).to_be_hidden()


class SystemInfoTests(ConsoleCase):
    def test_api_base_and_curl_example_end_in_v1(self):
        page = self.open("system")
        origin = self.base.rstrip("/")
        expect(page.locator("#sys-base")).to_have_text(origin + "/v1")
        expect(page.locator("#sys-key")).to_contain_text(f'curl -H "X-API-Key: $ANPR_KEY" {origin}/v1/events?limit=5')

    def test_webhook_delivery_counts_are_shown(self):
        self.state.admin.legacy = True  # newer servers: the list is on the Connections page (RoleTests)
        page = self.open("system")
        counts = page.locator("#sys-wh-stats")
        expect(counts).to_contain_text("128 delivered")
        expect(counts).to_contain_text("1 dead")
        head = page.locator("#sys-wh thead")
        expect(head).to_contain_text("Signed")
        expect(head).not_to_contain_text("Timeout")  # anpr-server does not report one


class PrefixTests(ConsoleCase):
    prefix = "/anpr"

    def test_api_base_keeps_the_reverse_proxy_prefix(self):
        page = self.open("system")
        self.assertTrue(self.base.endswith("/anpr/"))
        expect(page.locator("#sys-base")).to_have_text(self.base + "v1")


class CameraFormTests(ConsoleCase):
    def open_editor(self):
        page = self.open("cameras?edit=gate1")
        expect(page.locator("#c-fps")).to_have_value("6")
        expect(page.locator("#c-roi-y1")).to_have_value("0.25")
        return page

    def test_clearing_optional_settings_sends_nulls(self):
        page = self.open_editor()
        page.fill("#c-fps", "")
        page.click("#c-roi-clear")
        page.click("#cam-save")
        self.wait_until(lambda: self.state.last_patch is not None, what="the PATCH")
        self.assertEqual(self.state.last_patch, {"fps": None, "roi": None})
        spec = self.state.cameras["gate1"]["spec"]
        self.assertIsNone(spec["fps"])
        self.assertIsNone(spec["roi"])
        expect(page.locator("#cam-form")).to_be_hidden()

    def test_plate_search_mode_is_sent_and_reset(self):
        page = self.open_editor()
        expect(page.locator("#c-mode")).to_have_value("")
        page.select_option("#c-mode", "full_frame")
        page.click("#cam-save")
        self.wait_until(lambda: self.state.last_patch is not None, what="the PATCH")
        self.assertEqual(self.state.last_patch, {"detect_mode": "full_frame"})
        self.assertEqual(self.state.cameras["gate1"]["spec"]["detect_mode"], "full_frame")
        expect(page.locator("#cam-form")).to_be_hidden()
        # the editor shows the stored mode; "Server default" sends null
        self.state.last_patch = None
        page = self.open_editor()
        expect(page.locator("#c-mode")).to_have_value("full_frame")
        page.select_option("#c-mode", "")
        page.click("#cam-save")
        self.wait_until(lambda: self.state.last_patch is not None, what="the second PATCH")
        self.assertEqual(self.state.last_patch, {"detect_mode": None})
        self.assertIsNone(self.state.cameras["gate1"]["spec"]["detect_mode"])

    def test_new_camera_sends_the_chosen_mode(self):
        page = self.open("cameras?new=1")
        page.fill("#c-id", "gate9")
        page.fill("#c-url", "rtsp://10.0.0.9/stream")
        page.select_option("#c-mode", "vehicle_first")
        page.click("#cam-save")
        self.wait_until(lambda: self.state.last_create is not None, what="the POST")
        self.assertEqual(self.state.last_create["detect_mode"], "vehicle_first")

    def test_a_camera_without_pictures_left_is_shown_as_paused(self):
        self.state.cameras["gate1"]["paused"] = "daily_limit"
        page = self.open("cameras")
        row = page.locator('#cam-body tr[data-id="gate1"]')
        expect(row.locator(".badge")).to_have_text("Paused")
        expect(row).to_contain_text("Daily limit reached, goes on at midnight")
        page = self.open("live")
        tile = page.locator(".tile", has_text="gate1")
        expect(tile.locator(".badge")).to_have_text("Paused")
        expect(tile).to_contain_text("goes on at midnight")

    def test_unchanged_form_sends_nothing(self):
        page = self.open_editor()
        page.click("#cam-save")
        expect(page.locator("#toasts")).to_contain_text("No changes to save.")
        self.assertIsNone(self.state.last_patch)

    def test_id_and_fps_follow_the_server_rules(self):
        page = self.open("cameras?new=1")
        page.fill("#c-id", "..")
        page.fill("#c-url", "rtsp://10.0.0.5/stream")
        page.click("#cam-save")
        expect(page.locator("#c-id-err")).to_be_visible()
        page.fill("#c-id", "yard.cam-2")
        page.fill("#c-fps", "0.1")
        page.click("#cam-save")
        expect(page.locator("#c-fps-err")).to_be_visible()
        self.assertIsNone(self.state.last_create)
        page.fill("#c-fps", "0.2")
        page.click("#cam-save")
        self.wait_until(lambda: self.state.last_create is not None, what="the POST")
        self.assertEqual(self.state.last_create["id"], "yard.cam-2")
        self.assertEqual(self.state.last_create["fps"], 0.2)
        self.assertIn("yard.cam-2", self.state.cameras)

    def test_roi_editor_asks_for_a_frame_without_boxes(self):
        page = self.open_editor()
        page.click("#c-roi-draw")
        expect(page.locator("#c-roi-stage")).to_be_visible()
        frames = self.requests("/v1/cameras/gate1/frame.jpg")
        self.assertTrue(frames)
        self.assertTrue(all(parse_qs(r["query"]).get("annotate") == ["0"] for r in frames), frames)


class SignInMixin:
    stored_key = False

    def sign_in(self, key: str):
        page = self.new_page()
        page.goto(self.base)
        expect(page.locator("#signin")).to_be_visible()
        page.fill("#si-key", key)
        page.click("#si-submit")
        expect(page.locator("#shell")).to_be_visible()
        return page


class UrlSafeKeyTests(SignInMixin, ConsoleCase):
    key = "Ab+c/d=e:f@g~h"  # characters the server reads unchanged (or decodes: %2B, %3D) from ?api_key=

    def test_reserved_characters_survive_stream_and_media_urls(self):
        page = self.sign_in(self.key)
        self.wait_live(page)
        expect(page.locator('#tiles img.tile-img[src*="/mjpeg"]').first).to_be_attached()
        self.wait_until(lambda: any(r["status"] == 200 for r in self.requests("/v1/cameras/gate1/mjpeg")), what="the MJPEG stream")
        page.wait_for_timeout(800)
        refused = [r["path"] for r in list(self.state.requests) if r["status"] == 401 and "api_key=" in r["query"]]
        self.assertEqual(refused, [], "a key carried in the URL was refused")
        expect(page.locator("#toasts")).not_to_contain_text("cannot read this API key")


class UrlUnsafeKeyTests(SignInMixin, ConsoleCase):
    key = "ab&cd#ef"  # the server cannot read "&" or "#" from a query string

    def test_key_unreadable_from_urls_is_reported(self):
        page = self.sign_in(self.key)
        expect(page.locator("#toasts")).to_contain_text("cannot read this API key from a link")


class AdminCase(ConsoleCase):
    """The admin area: companies, connections, database (SPEC, "Companies, live API and admin area")."""

    def setUp(self) -> None:
        super().setUp()
        self.admin = self.state.admin
        self.state.add_company_data(25)

    def sent(self, method: str, path: str) -> list[dict]:
        return [r for r in self.requests(path) if r["method"] == method]

    def confirm(self, page, label: str) -> None:
        expect(page.locator("#modal")).to_be_visible()
        page.locator("#modal").get_by_role("button", name=label, exact=True).click()
        expect(page.locator("#modal")).to_be_hidden()

    def open_company(self, cid: str = "acme"):
        page = self.open("companies?id=" + cid)
        expect(page.locator("#ce-name")).to_be_visible()
        return page


class CompaniesTests(AdminCase):
    def test_table_shows_state_use_and_escapes_names(self):
        page = self.open("companies")
        expect(page.locator("#co-body tr")).to_have_count(4)
        row = page.locator('#co-body tr[data-id="acme"]')
        expect(row).to_contain_text("Active")
        expect(row).to_contain_text("of 20,000")
        expect(row).to_contain_text("2 live · 1 set up here")
        expect(page.locator('#co-body tr[data-id="cityview"]')).to_contain_text("CityView <b>Traffic</b>")
        expect(page.locator('#co-body tr[data-id="cityview"]')).to_contain_text("Switched off")
        expect(page.locator('#co-body tr[data-id="north-gate"]')).to_contain_text("Access has ended")
        expect(page.locator('#co-body tr[data-id="sentinel"]')).to_contain_text("no limit")

    def test_add_company_shows_the_key_once_with_a_message(self):
        page = self.open("companies")
        page.click("#co-add")
        page.fill("#cn-name", "Metro Parking (Pune)")
        expect(page.locator("#cn-id")).to_have_value("metro-parking-pune")
        page.fill("#cn-images_per_day", "5000")
        page.fill("#cn-expires", "2099-12-31")
        page.check("#cn-lan")
        page.click("#cn-save")
        dlg = page.locator("#secret-dlg")
        expect(dlg).to_be_visible()
        body = self.admin.last_body
        self.assertEqual((body["id"], body["images_per_day"], body["requests_per_minute"], body["max_cameras"], body["allow_lan"]), ("metro-parking-pune", 5000, 0, 0, True))
        self.assertGreater(body["expires_ms"], 4_000_000_000_000)
        key = page.locator("#secret-lines [data-secret]").text_content()
        self.assertEqual(self.admin.secrets[key][0], "metro-parking-pune")
        expect(dlg).to_contain_text("shown only this once")
        expect(dlg).to_contain_text("works only on this computer")  # the tests run on 127.0.0.1
        origin = self.base.rstrip("/")
        message = page.locator("#secret-msg").text_content()
        for part in (f"Base URL: {origin}\n", f"API key: {key}\n", f"API guide: {origin}/docs\n", f'curl -H "X-API-Key: {key}" -F "image=@photo.jpg" {origin}/v1/detect'):
            self.assertIn(part, message)
        page.keyboard.press("Escape")  # nothing copied yet: asks first
        self.confirm(page, "Cancel")
        expect(dlg).to_be_visible()
        page.evaluate("document.addEventListener('copy', () => { window.__copied = document.activeElement.value; })")
        page.evaluate("Object.defineProperty(window, 'isSecureContext', { value: false })")  # plain http on the LAN
        page.click("#secret-copy")
        self.assertEqual(page.evaluate("window.__copied"), message)
        page.click("#secret-done")
        expect(dlg).to_be_hidden()
        self.wait_until(lambda: key not in page.content(), what="the key gone from the page")
        expect(page.locator('#co-body tr[data-id="metro-parking-pune"]')).to_be_visible()

    def test_wrong_values_are_explained_and_not_sent(self):
        page = self.open("companies")
        expect(page.locator("#co-body tr")).to_have_count(4)
        page.click("#co-add")
        page.fill("#cn-name", "Acme")
        expect(page.locator("#cn-id")).to_have_value("acme-2")  # "acme" exists
        page.fill("#cn-id", "admin")
        page.fill("#cn-max_cameras", "1.5")
        page.fill("#cn-expires", "2020-01-01")
        page.click("#cn-save")
        for fid in ("#cn-id-err", "#cn-max_cameras-err", "#cn-expires-err"):
            expect(page.locator(fid)).to_be_visible()
        self.assertEqual(self.sent("POST", "/v1/admin/companies"), [])
        page.fill("#cn-id", "ACME.x")
        page.click("#cn-save")
        expect(page.locator("#cn-id-err")).to_contain_text("small letters")

    def test_refusal_of_the_server_is_shown_in_the_form(self):
        with self.state.lock:
            self.state.add_event("oldco.gate", publish=False)
        page = self.open("companies")
        expect(page.locator("#co-body tr")).to_have_count(4)
        page.click("#co-add")
        page.fill("#cn-name", "Oldco")
        page.click("#cn-save")
        expect(page.locator("#cn-form-error")).to_contain_text("still exist")

    def test_details_chart_limits_and_switch(self):
        page = self.open_company()
        expect(page.locator("#chart-company g.bar")).to_have_count(31)
        page.click("#ce-save")
        expect(page.locator("#toasts")).to_contain_text("No changes to save.")
        page.fill("#ce-images_per_day", "")
        page.fill("#ce-contact", "Control room")
        page.click("#ce-save")
        expect(page.locator("#toasts")).to_contain_text("Changes saved.")
        self.assertEqual(self.admin.last_body, {"images_per_day": 0, "contact": "Control room"})
        page.click("#co-toggle")
        self.confirm(page, "Switch off")
        expect(page.locator("#co-toggle")).to_have_text("Switch on")
        self.assertFalse(self.admin.companies["acme"]["enabled"])
        page.click("#co-toggle")  # switching on needs no question
        expect(page.locator("#co-toggle")).to_have_text("Switch off")

    def test_end_date_can_be_cleared(self):
        page = self.open_company("north-gate")
        self.assertRegex(page.locator("#ce-expires").input_value(), r"^\d{4}-\d\d-\d\d$")
        page.fill("#ce-expires", "")
        page.click("#ce-save")
        expect(page.locator("#co-badges")).to_contain_text("Active")
        self.assertEqual(self.admin.last_body, {"expires_ms": None})

    def test_keys_are_made_and_removed(self):
        page = self.open_company()
        page.fill("#co-key-name", "Site Pune")
        page.click("#co-key-add")
        expect(page.locator("#secret-dlg")).to_be_visible()
        page.locator("#secret-lines").get_by_role("button", name="Copy API key").click()
        page.keyboard.press("Escape")
        expect(page.locator("#secret-dlg")).to_be_hidden()
        expect(page.locator("#co-keys tr")).to_have_count(2)
        page.get_by_role("button", name="Remove key Main").click()
        self.confirm(page, "Remove key")
        expect(page.locator("#co-keys tr")).to_have_count(1)
        self.assertNotIn("anpr_acme_key", self.admin.secrets)

    def test_events_link_filters_by_company(self):
        page = self.open_company()
        page.click("#co-events")
        expect(page.locator("#ev-body tr[data-i]")).to_have_count(25)
        expect(page.locator("#f-company")).to_have_value("acme")
        self.assertEqual(parse_qs(self.requests("/v1/events")[-1]["query"]).get("company"), ["acme"])

    def test_removal_asks_what_happens_to_the_events(self):
        for choice, data, left in (("Remove, keep events", "keep", 25), ("Remove and delete events", "delete", 0)):
            with self.subTest(data=data):
                if "acme" not in self.admin.companies:
                    self.admin.add_company({"id": "acme", "name": "Acme VMS"}, "anpr_acme_2")
                page = self.open_company()
                page.click("#co-remove")
                self.confirm(page, choice)
                expect(page.locator("#co-drawer")).to_be_hidden()
                expect(page.locator("#toasts")).to_contain_text("Acme VMS removed.")
                self.assertEqual(self.sent("DELETE", "/v1/admin/companies/acme")[-1]["query"], "data=" + data)
                self.assertEqual(sum(e["camera_id"].startswith("acme.") for e in self.state.events), left)

    def test_polling_stops_when_the_page_is_left(self):
        page = self.open("connections")
        self.wait_until(lambda: len(self.requests("/v1/admin/connections")) >= 2, what="the page refreshing itself")
        page.evaluate("location.hash = '#database'")
        expect(page.locator("#db-content")).to_be_visible()
        n = len(self.requests("/v1/admin/connections"))
        page.wait_for_timeout(3600)
        self.assertEqual(len(self.requests("/v1/admin/connections")), n)


class ConnectionsTests(AdminCase):
    def test_load_clients_and_refused_keys(self):
        page = self.open("connections")
        expect(page.locator("#cx-kpis .kpi")).to_have_count(4)
        expect(page.locator("#cx-kpis")).to_contain_text("of 64")
        expect(page.locator("#cx-clients tr")).to_have_count(5)
        wrong = page.locator("#cx-clients tr.lv-alert")
        expect(wrong).to_have_count(1)
        expect(wrong).to_contain_text("Wrong key")
        expect(wrong).to_contain_text("198.51.100.77")
        expect(page.locator("#cx-clients tr.lv-watch")).to_contain_text("Switched off")
        expect(page.locator("#cx-summary")).to_contain_text("3 programs connected · 2 refused")

    @unittest.skipUnless(mock.cv2 is not None, "needs numpy + opencv-python")
    def test_live_page_shows_the_cameras_that_send_pictures(self):
        page = self.open("live")
        tile = page.locator('#tiles .tile[data-id="acme.gate-1"]')
        expect(tile.locator(".tile-name")).to_have_text("gate-1")
        expect(tile.locator(".tile-meta")).to_contain_text("pictures/s")
        expect(tile.locator(".badge")).to_have_text("Live")
        self.assertEqual(tile.locator("button").count(), 1, "only full screen: the company starts and ends it")
        self.wait_until(lambda: len(self.requests("/v1/live/acme.gate-1/frame.jpg")) >= 3, what="a new picture every second")
        self.wait_until(lambda: tile.locator("img.tile-img").evaluate("(i) => i.naturalWidth") == 960, what="the picture")
        expect(page.locator("#live-summary")).to_contain_text("3 cameras sending pictures")
        expect(page.locator("#tiles .tile-advice:visible")).to_contain_text("Move the camera closer")
        expect(page.locator('#feed-camera option[value="acme.gate-1"]')).to_have_count(1)
        page.select_option("#preview-mode", "off")
        expect(tile.locator("img.tile-img")).to_have_count(0)

    @unittest.skipUnless(mock.cv2 is not None, "needs numpy + opencv-python")
    def test_live_camera_advice_and_last_picture(self):
        page = self.open("connections")
        expect(page.locator("#cx-live tr")).to_have_count(3)
        expect(page.locator("#cx-live .advice")).to_contain_text("Move the camera closer")
        page.get_by_role("button", name="Show the last picture of acme.gate-1").click()
        expect(page.locator("#pic-img")).to_be_visible()
        self.wait_until(lambda: page.evaluate("document.querySelector('#pic-img').naturalWidth") == 960, what="the picture")
        page.keyboard.press("Escape")
        expect(page.locator("#pic-dlg")).to_be_hidden()

    def test_webhooks_add_test_remove(self):
        page = self.open("connections")
        rows = page.locator("#cx-hooks tr")
        expect(rows).to_have_count(2)
        expect(rows.first).to_contain_text("From the configuration file")
        expect(rows.first.get_by_role("button")).to_have_count(0)
        expect(rows.nth(1)).to_contain_text("4 times in a row: the server answered 502")
        page.click("#cx-hook-add")
        page.fill("#hk-url", "ftp://nowhere")
        page.click("#hk-save")
        expect(page.locator("#hk-url-err")).to_be_visible()
        page.fill("#hk-url", "http://loopback.example/x")
        page.click("#hk-save")
        expect(page.locator("#hk-error")).to_contain_text("not allowed")
        page.fill("#hk-url", "https://new.example/hook")
        page.select_option("#hk-events", "alert")
        page.fill("#hk-cameras", "gate1, gate2")
        page.click("#hk-save")
        expect(page.locator("#secret-dlg")).to_contain_text("shown only this once")
        self.assertEqual(self.admin.last_body, {"url": "https://new.example/hook", "events": ["alert"], "cameras": ["gate1", "gate2"]})
        page.click("#secret-copy")
        page.click("#secret-done")
        row = rows.filter(has_text="new.example")
        expect(row).to_contain_text("Nothing sent yet")
        row.get_by_role("button", name="Test").click()
        expect(row).to_contain_text("Delivered")
        row.get_by_role("button", name="Remove webhook").click()
        self.confirm(page, "Remove webhook")
        expect(rows).to_have_count(2)

    def test_calls_are_filtered(self):
        page = self.open("connections")
        expect(page.locator("#cx-calls tr").first).to_contain_text("/v1/")
        page.check("#cx-errors")
        page.select_option("#cx-company", "acme")
        want = sum(1 for c in self.admin.calls if c["company"] == "acme" and c["status"] >= 400)
        self.assertGreater(want, 0)
        expect(page.locator("#cx-calls tr")).to_have_count(want)
        q = parse_qs(self.requests("/v1/admin/requests")[-1]["query"])
        self.assertEqual((q["company"], q["errors"]), (["acme"], ["true"]))
        page.select_option("#cx-company", "north-gate")
        expect(page.locator("#cx-calls")).to_contain_text("No calls match")

    def test_error_and_recovery(self):
        self.admin.fail["/connections"] = mock.error(500, "internal", "internal error")
        page = self.open("connections")
        expect(page.locator("#cx-error")).to_contain_text("Could not load the connections.")
        expect(page.locator("#cx-clients")).to_be_hidden()
        self.admin.fail.clear()
        page.locator("#cx-error").get_by_role("button", name="Retry").click()
        expect(page.locator("#cx-error")).to_be_hidden()
        expect(page.locator("#cx-clients tr")).to_have_count(5)

    def test_refresh_keeps_the_keyboard_focus(self):
        page = self.open("connections")
        btn = page.locator('#cx-hooks button[data-act="test"]')
        btn.focus()
        n = len(self.requests("/v1/admin/connections"))
        self.wait_until(lambda: len(self.requests("/v1/admin/connections")) >= n + 2, what="two refreshes")
        page.wait_for_timeout(200)
        expect(btn).to_be_focused()


class DatabaseTests(AdminCase):
    def test_state_check_and_tidy_up(self):
        page = self.open("database")
        expect(page.locator("#db-state")).to_contain_text("Connected")
        expect(page.locator("#db-state")).to_contain_text("1 for writing, 4 for reading")
        expect(page.locator("#db-state")).to_contain_text("121 GB of 476 GB")
        expect(page.locator("#db-tables")).to_contain_text("Webhook messages waiting")
        page.click("#db-optimize")
        expect(page.locator("#toasts")).to_contain_text("38 MB given back")
        page.click("#db-check")
        expect(page.locator("#db-state")).to_contain_text("No damage found")
        self.admin.problems = ["row 7 missing from index"]
        page.click("#db-check")
        expect(page.locator("#db-state")).to_contain_text("row 7 missing from index")

    def test_limits_are_saved_and_stricter_ones_confirmed(self):
        page = self.open("database")
        expect(page.locator("#db-days")).to_have_value("90")
        page.fill("#db-days", "30")
        page.click("#db-clean")
        expect(page.locator("#toasts")).to_contain_text("Save your changes first")
        page.click("#db-keep-save")
        self.confirm(page, "Cancel")
        self.assertEqual(self.sent("PATCH", "/v1/admin/settings"), [])
        page.click("#db-keep-save")
        self.confirm(page, "Save")
        expect(page.locator("#toasts")).to_contain_text("Saved.")
        self.assertEqual(self.admin.last_body, {"retention_days": 30})
        page.fill("#db-days", "")
        page.fill("#db-gb", "250.5")
        page.click("#db-keep-save")  # less strict: no question
        self.wait_until(lambda: self.admin.last_body == {"retention_days": 0, "max_evidence_gb": 250.5}, what="the second PATCH")
        expect(page.locator("#db-days")).to_have_value("")
        page.click("#db-clean")
        expect(page.locator("#toasts")).to_contain_text("nothing to delete")
        self.admin.last_cleanup = {**self.admin.last_cleanup, "error": "disk image is malformed"}
        page.reload()
        expect(page.locator("#db-last-clean")).to_contain_text("Not finished because of a database error: disk image is malformed. Run the health check.")

    def test_delete_older_asks_first(self):
        page = self.open("database")
        expect(page.locator("#db-content")).to_be_visible()
        page.click("#db-older-go")
        expect(page.locator("#db-older-days-err")).to_be_visible()
        page.fill("#db-older-days", "1")
        page.click("#db-older-go")
        self.assertEqual(self.sent("POST", "/v1/admin/database/cleanup"), [])
        self.confirm(page, "Delete")
        expect(page.locator("#toasts")).to_contain_text("deleted")
        self.assertEqual(self.admin.last_body, {"older_than_days": 1})

    def test_backups(self):
        page = self.open("database")
        rows = page.locator("#db-bk-body tr")
        expect(rows).to_have_count(5)
        page.click("#db-bk-now")
        expect(rows).to_have_count(6)
        name = self.admin.backups[1]["name"]
        with page.expect_download() as dl:
            page.get_by_role("button", name=f"Download backup {name}").click()
        self.assertEqual(dl.value.suggested_filename, name)
        self.assertTrue(Path(dl.value.path()).read_bytes().startswith(b"SQLite format 3"))
        page.get_by_role("button", name=f"Restore backup {name}").click()
        expect(page.locator("#modal-text")).to_contain_text("next start of the server")
        expect(page.locator("#modal-text")).to_contain_text("current database is saved")
        self.confirm(page, "Restore at the next start")
        expect(page.locator("#db-pending")).to_contain_text(name)
        page.click("#db-pending button")
        expect(page.locator("#db-pending")).to_be_hidden()
        self.assertIsNone(self.admin.restore_pending)
        page.get_by_role("button", name=f"Delete backup {name}").click()
        self.confirm(page, "Delete backup")
        expect(rows).to_have_count(5)
        page.fill("#db-every", "")
        page.fill("#db-keepn", "0")
        page.click("#db-bk-save")
        expect(page.locator("#db-bk-err")).to_be_visible()
        page.fill("#db-keepn", "3")
        page.click("#db-bk-save")
        self.wait_until(lambda: self.admin.last_body == {"backup_every_hours": 0, "backup_keep": 3}, what="the schedule")

    def test_refresh_does_not_overwrite_what_is_being_typed(self):
        page = self.open("database")
        page.fill("#db-days", "45")
        page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")  # refreshes at once
        self.wait_until(lambda: len(self.requests("/v1/admin/database")) >= 2, what="a refresh")
        page.wait_for_timeout(200)
        expect(page.locator("#db-days")).to_have_value("45")


class RoleTests(SignInMixin, ConsoleCase):
    def setUp(self) -> None:
        super().setUp()
        self.state.add_company_data(25)

    def test_company_sees_only_its_own_pages(self):
        page = self.sign_in("anpr_acme_key")
        expect(page.locator("#who")).to_have_text("Acme VMS")
        for view in ("system", "companies", "connections", "database"):
            expect(page.locator(f'.nav a[data-view="{view}"]')).to_be_hidden()
            page.evaluate(f"location.hash = '#{view}'")
            expect(page).to_have_url(re.compile("#live$"))
        page.evaluate("location.hash = '#events'")
        expect(page.locator("#ev-body tr[data-i]")).to_have_count(25)
        expect(page.locator("#f-company-wrap")).to_be_hidden()
        page.evaluate("location.hash = '#cameras'")
        expect(page.locator("#cam-body tr")).to_have_count(1)
        page.click("#cam-add")
        expect(page.locator("#c-url-help")).to_contain_text("RTSP, or HTTP(S)")
        expect(page.locator("#c-url-help")).not_to_contain_text("USB")
        self.assertEqual([r["path"] for r in list(self.state.requests) if r["status"] == 403], [], "a page asked for something a company may not have")

    def test_reload_on_an_admin_address_never_asks_for_admin_data(self):
        self.context.add_init_script(script="localStorage.setItem('anpr.apiKey', 'anpr_acme_key')")
        page = self.new_page()
        page.goto(self.base + "#system")
        expect(page.locator("#who")).to_have_text("Acme VMS")
        expect(page.locator("#view-live")).to_be_visible()
        self.assertEqual([r["path"] for r in list(self.state.requests) if r["status"] == 403 or r["path"] == "/v1/stats"], [])

    def test_switched_off_and_expired_companies_are_told_why(self):
        page = self.new_page()
        page.goto(self.base)
        for key, text in (("anpr_cityview_key", "switched off"), ("anpr_north-gate_key", "has ended")):
            page.fill("#si-key", key)
            page.click("#si-submit")
            expect(page.locator("#si-error")).to_contain_text(text)
        page = self.sign_in("anpr_acme_key")
        expect(page.locator("#who")).to_have_text("Acme VMS")
        self.state.admin.companies["acme"]["enabled"] = False
        page.evaluate("location.hash = '#events'")
        expect(page.locator("#signin")).to_be_visible()
        expect(page.locator("#si-error")).to_contain_text("switched off")

    def test_admin_sees_everything(self):
        page = self.sign_in(KEY)
        for view in ("system", "companies", "connections", "database"):
            expect(page.locator(f'.nav a[data-view="{view}"]')).to_be_visible()
        expect(page.locator("#who")).to_be_hidden()
        page.click('.nav a[data-view="system"]')
        expect(page.locator('#sys-wh a[href="#connections"]')).to_be_visible()
        expect(page.locator("#sys-wh table")).to_have_count(0)

    def test_older_server_has_no_admin_pages(self):
        self.state.admin.legacy = True
        page = self.sign_in(KEY)
        expect(page.locator('.nav a[data-view="system"]')).to_be_visible()
        expect(page.locator("#nav-admin")).to_be_hidden()
        page.evaluate("location.hash = '#companies'")
        expect(page).to_have_url(re.compile("#live$"))

    def test_role_is_asked_again_when_the_server_did_not_answer(self):
        self.state.admin.me_fails = 1
        self.context.add_init_script(script=f"localStorage.setItem('anpr.apiKey', '{KEY}')")
        page = self.new_page()
        page.goto(self.base + "#database")
        expect(page.locator("#view-live")).to_be_visible()
        expect(page.locator("#db-content")).to_be_visible()  # back at the asked address
        expect(page.locator("#view-live")).to_be_hidden()

    def test_navigation_fits(self):
        page = self.sign_in(KEY)
        expect(page.locator("#nav-admin")).to_be_visible()
        self.wait_live(page)
        page.evaluate("document.querySelector('#conn-text').textContent = 'Reconnecting'")  # the longest state
        for width in (1920, 1501, 1500, 1341, 1340, 1280, 1101, 1100, 881, 880, 721, 720, 390, 360):
            page.set_viewport_size({"width": width, "height": 800})
            page.wait_for_timeout(100)
            over = page.evaluate("(() => { const n = document.querySelector('.nav'); return [n.scrollWidth - n.clientWidth, document.documentElement.scrollWidth - innerWidth]; })()")
            self.assertEqual(over, [0, 0], f"at {width} px")


class StreamGapTests(ConsoleCase):
    def test_lagged_stream_fills_the_gap_from_history(self):
        page = self.open("live")
        self.wait_live(page)
        before = len(self.requests("/v1/events"))
        ev = self.state.add_event("gate1", "KA01ZZ0001", "confirmed", publish=False)  # missed by the stream
        self.state.push("lagged", "", {"skipped": 3})
        expect(page.locator(f'#feed-list li[data-id="{ev["id"]}"]')).to_be_visible()
        self.assertGreater(len(self.requests("/v1/events")), before)


class FrameGuardTests(ConsoleCase):
    def test_refuses_to_run_inside_another_origin(self):
        page = self.new_page()
        page.set_content(f'<iframe src="{self.base}" width="900" height="600"></iframe>')
        frame = page.frame_locator("iframe")
        expect(frame.locator("#framed")).to_be_visible()
        expect(frame.locator("#framed a")).to_have_attribute("target", "_blank")
        expect(frame.locator("#shell")).to_be_hidden()
        expect(frame.locator("#signin")).to_be_hidden()
        page.wait_for_timeout(300)
        self.assertEqual(self.requests("/v1/cameras"), [], "the framed console must not start")


class StaticChecks(unittest.TestCase):
    def test_index_is_utf8_and_its_inline_scripts_parse(self):
        text = INDEX.read_bytes().decode("utf-8")  # include_str! needs valid UTF-8
        scripts = re.findall(r"<script>(.*?)</script>", text, re.S)
        self.assertTrue(scripts)
        self.assertNotRegex(text, r"<script[^>]*\bsrc=", "the console must not load scripts from anywhere")
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            for i, body in enumerate(scripts):
                path = Path(tmp) / f"script{i}.js"
                path.write_text(body, encoding="utf-8")
                res = subprocess.run([node, "--check", str(path)], capture_output=True, text=True, timeout=60)
                self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
