# ANPR API for VMS developers

This service reads Indian number plates. Your software sends pictures as JSON and gets the plates
and vehicles back as JSON. You received two things from the operator of the service:

* the **base URL**, for example `https://anpr.example.com`
* your **API key**, for example `anpr_0f3c...`

Every call needs the key in the header `X-API-Key: <key>` (`Authorization: Bearer <key>` works too).
Keep it on your server or in your recorder software, never in a web page. Over the internet use only an
`https://` address, because the key travels with every call.

There are three ways to use the service:

| You have | Use |
|---|---|
| single pictures | [`POST /v1/detect`](#2-one-picture) |
| the running video of a camera in your VMS | [`POST /v1/live`](#3-the-running-video-of-a-camera), picture by picture. **This is the usual way for a VMS.** |
| a camera the ANPR server can reach itself | [`POST /v1/cameras`](#5-cameras-the-server-reads-itself) with its stream address |

The machine-readable description (OpenAPI 3.1) is at
[`https://anpr.example.com/v1/openapi.json`](https://anpr.example.com/v1/openapi.json).

1. [Check your key](#1-check-your-key)
2. [One picture](#2-one-picture)
3. [The running video of a camera](#3-the-running-video-of-a-camera)
4. [Complete programs](#4-complete-programs)
5. [Cameras the server reads itself](#5-cameras-the-server-reads-itself)
6. [Getting the events](#6-getting-the-events)
7. [Errors](#7-errors)
8. [Limits](#8-limits)
9. [What makes a camera good for number plates](#9-what-makes-a-camera-good-for-number-plates)
10. [All calls](#10-all-calls)

## 1. Check your key

```bash
# your base URL and your API key
export ANPR_URL="https://anpr.example.com"
export ANPR_KEY="anpr_..."

curl -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/me"
```

```json
{
  "ok": true,
  "role": "company",
  "company": {"id": "acme", "name": "Acme Vision"},
  "key": {"id": "key_5b1f0c", "name": "Main"},
  "base_url": "https://anpr.example.com",
  "docs_url": "https://anpr.example.com/docs",
  "limits": {"requests_per_minute": 1200, "images_per_day": 0, "max_cameras": 4, "expires_ms": null},
  "today": {"requests": 5210, "images": 5180, "plates": 412, "errors": 3}
}
```

`limits` is what the operator has set for you; `0` means no limit. `company.id` is the beginning of all your
camera names: you send `gate-1`, answers contain `acme.gate-1`. Both forms are accepted everywhere, and you
only ever see your own cameras, events and pictures.

## 2. One picture

`POST /v1/detect` with a JPEG or PNG as base64:

```json
{"image_base64": "/9j/4AAQSkZJRgABAQ...", "detail": false}
```

Answer:

```json
{
  "ok": true,
  "results": [
    {
      "plate": "KA05MN1234", "status": "read", "confidence": 0.97,
      "state": "KA", "state_name": "Karnataka",
      "plate_box": [812, 640, 1010, 702],
      "vehicle": "car", "vehicle_confidence": 0.93, "color": "white",
      "vehicle_box": [601, 300, 1204, 760]
    }
  ],
  "image": null,
  "timing_ms": {"decode": 6.2, "detect": 48.0, "verify": 2.9, "ocr": 38.5, "total": 101.7}
}
```

`results` has one entry for each vehicle and is empty when the picture shows none. What to do with
an entry depends on `status`:

| `status` | Meaning |
|---|---|
| `read` | the plate was read: use it |
| `uncertain` | `plate` is only a guess: show it to a person, do not open a barrier with it |
| `unreadable` | there is a plate, but too small, blurred or covered |
| `none` | a vehicle without a visible plate |

* Boxes are `[x1, y1, x2, y2]`: left, top, right, bottom in pixels of the picture you sent, `null` when there is none.
* `plate`, `confidence`, `state`, `state_name` and `color` are `null` when they are not known.
* Members may be added later: ignore names you do not know.

Other options in the JSON: `roi` (`[x1, y1, x2, y2]` with values from 0 to 1: look only at this part),
`detect_mode` (`"full_frame"` for close-up pictures in which the vehicle is not fully visible),
`save` (`true`: store the vehicles as events) and `camera_id` (the name for these events). `"detail": false`
leaves out `scene`, a much longer description of the same result.

Instead of JSON you can send the picture as `multipart/form-data` (field `image`, options as further fields) or
as the raw body with `Content-Type: image/jpeg` and the options in the address (`/v1/detect?detail=false`). Both save the
33 % that base64 adds.

## 3. The running video of a camera

Send the pictures of the video one after another to `POST /v1/live`. The camera needs no
registration; choose a name of letters, digits, `-` and `_`.

```json
{"camera_id": "gate-1", "ts_ms": 1798014601123, "image_base64": "/9j/4AAQSkZJRgABAQ..."}
```

### What to send

* **4 to 10 pictures per second** for each camera. 5 is a good start; use 10 where vehicles pass quickly.
  At 5 per second one camera makes 300 calls per minute: compare that with `requests_per_minute` in `/v1/me`.
* **1280 to 1920 pixels wide**, JPEG quality 80 to 90. What counts is the plate:
  [about 100 pixels wide](#9-what-makes-a-camera-good-for-number-plates). Do not enlarge pictures.
* **One request at a time for each camera**: send the next picture after the answer to the one before. When an answer
  takes longer than your interval, leave out the pictures in between and send the newest. Never build a queue.
  Different cameras can send at the same time.
* **Keep the HTTP connection open** and use it again (in most libraries: create one client or session and reuse it).
  A new connection for every picture costs time, with https a lot of it.
* `ts_ms` is the time the picture was taken in milliseconds since 1970 (UTC). It is optional, but gives exact event times. A clock
  that only counts whole seconds is good enough.
* A picture of 300 KB at 5 per second needs about 16 Mbit/s as JSON. As raw body it needs 12 Mbit/s: `Content-Type: image/jpeg`
  and the options in the address, `/v1/live?camera_id=gate-1&ts_ms=1798014601123`. Multipart works as well.
* `roi` and `detect_mode` as in `/v1/detect`. With `"save": false` vehicles are reported but not stored; then
  they cannot be asked for later and have no usable `seq`.

### What comes back

```json
{
  "ok": true, "camera_id": "acme.gate-1", "frame": 57, "analysed": true,
  "image": {"width": 1920, "height": 1080},
  "results": [
    {
      "plate": "KA05MN1234", "status": "confirmed", "confidence": 0.97,
      "state": "KA", "state_name": "Karnataka",
      "plate_box": [812, 640, 1010, 702],
      "vehicle": "car", "vehicle_confidence": 0.93, "color": "white",
      "vehicle_box": [601, 300, 1204, 760],
      "track_id": 7
    }
  ],
  "events": [],
  "timing_ms": {"decode": 6.1, "detect": 35.0, "ocr": 8.2, "total": 51.0}
}
```

| Member | Use it for |
|---|---|
| `results` | **drawing**: every vehicle in this picture. It comes again with every picture as long as the vehicle is visible. |
| `events` | **storing**: vehicles that are finished since the last answer, each vehicle once, with its final plate. |

`status` in `results` is `confirmed` (several pictures agree on the plate), `reading` (not sure yet) or `none`.
`track_id` stays the same for the same vehicle from picture to picture.

`"analysed": false` is normal and not an error. `"skipped": "no_motion"`: nothing moved, and `results` repeats the
last analysis. `"skipped": "out_of_order"`: the picture is older than the one before. (One that is more than 10 seconds older
starts the camera anew, as when a recording is played again.)

A member `warning` says that `ts_ms` cannot be right, for example seconds instead of milliseconds. The server then uses the
time at which the picture arrived.

### Drawing the boxes

Boxes are in pixels of the picture you sent. Scale them to the size at which you show the video:

```js
const scale = canvas.width / answer.image.width;
for (const r of answer.results) {
  for (const box of [r.vehicle_box, r.plate_box]) {
    if (!box) continue;
    const [x1, y1, x2, y2] = box.map((v) => v * scale);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  }
  if (r.vehicle_box && r.plate) ctx.fillText(r.plate, r.vehicle_box[0] * scale, r.vehicle_box[1] * scale - 4);
}
```

Keep the boxes on the screen until the next answer arrives. The answer belongs to the picture you sent, so over
running video the boxes are about one answer time behind.

### Storing every vehicle once

Each entry of `events` is one vehicle that has passed. The most important members:

```json
{
  "id": "evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c", "seq": 1042,
  "camera_id": "acme.gate-1", "ts": "2026-12-23T08:30:01.123Z", "ts_ms": 1798014601123,
  "plate_text": "KA05MN1234", "plate_status": "confirmed", "plate_conf": 0.94, "state_code": "KA",
  "vehicle_type": "car", "vehicle_color": "white", "direction": "approaching",
  "full_image_url": "/media/acme.gate-1/20261223/083001123_evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c_full.jpg",
  "plate_image_url": "/media/acme.gate-1/20261223/083001123_evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c_plate.jpg"
}
```

1. Store the events, not the `results`. Make `id` the unique key in your database, so that nothing can be stored twice.
2. Act on `plate_status` `confirmed`. `unconfirmed` means a plate was seen but the pictures did not agree; `none` means no plate.
3. Keep the highest `seq` you have stored for each camera. An event is in one answer only; when that answer is lost
   (connection broken, your program or the server restarted), fetch what you missed:

   `GET /v1/events?camera_id=gate-1&after=1042`

   Do this when your program starts, after a failed call, and when an answer has `"frame": 1`, because the camera has then just begun.

Pictures need the key as well. Addresses that begin with `/` belong behind the base URL. Copy pictures you want
to keep: the operator deletes old ones after some time.

An event comes when the plate is certain or the vehicle has left. A live camera ends 60 seconds after its last picture; what it still knew
is then stored as events, and when the camera starts again within 24 hours, they come with its first answer.
`DELETE /v1/live/gate-1` ends it at once and returns the last events.

### Is my camera good enough?

`GET /v1/live` lists your running cameras, `GET /v1/live/gate-1` shows one:

```json
{
  "ok": true,
  "camera": {
    "camera_id": "acme.gate-1", "company": "acme", "frames": 5120, "analysed": 2210, "events": 34, "fps": 4.9,
    "width": 1920, "height": 1080, "first_ms": 1798014601123, "last_ms": 1798015646123, "avg_ms": 52.3,
    "vehicles_now": 1, "plate_width_px": 88,
    "advice": "Plates are only about 88 pixels wide; zoom in until they are 100 or more."
  }
}
```

`advice` is one plain sentence when plates are too small to read well, otherwise `null`. `GET /v1/live/gate-1/frame.jpg`
returns the last picture with the boxes drawn in.

## 4. Complete programs

Each program checks the key, reads one picture and follows a video. The live part does everything described above: it keeps the
connection open, waits when the server asks for it (429, 503), goes on after a lost connection and fetches the events it missed.
It needs `ANPR_URL` and `ANPR_KEY` in the environment. For a first test, save some pictures of a video in a folder:

```bash
ffmpeg -i video.mp4 -vf fps=5 -q:v 3 folder/%06d.jpg
```

In your own program replace the folder by the newest picture of your camera and `store` by your database.

**C#** (file `detect_and_live.cs`)

```csharp
// ANPR API in C#: read one picture, or follow the running video of a camera. Uses only the .NET
// class library; the same file works on .NET 6 or newer and on .NET Framework 4.8 (there add
// references to System.Net.Http and System.Runtime.Serialization).
// Set ANPR_URL and ANPR_KEY, then:
//
//   detect_and_live me
//   detect_and_live detect car.jpg
//   detect_and_live live gate-1 folder-with-jpegs
using System;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Runtime.Serialization;
using System.Runtime.Serialization.Json;
using System.Text;
using System.Threading.Tasks;

// The members of the JSON answers that this program uses; all others are ignored.
[DataContract] public class Answer
{
    [DataMember] public bool ok;
    [DataMember] public Error error;
    [DataMember] public string role;
    [DataMember] public Company company;
    [DataMember] public long frame;
    [DataMember] public Result[] results;
    [DataMember] public Event[] events;
}
[DataContract] public class Error
{
    [DataMember] public string code;
    [DataMember] public string message;
}
[DataContract] public class Company
{
    [DataMember] public string id;
    [DataMember] public string name;
}
[DataContract] public class Result
{
    [DataMember] public string plate;
    [DataMember] public string status;
    [DataMember] public double? confidence;
    [DataMember] public double[] plate_box;      // x1, y1, x2, y2 in pixels of the sent picture
    [DataMember] public string vehicle;
    [DataMember] public string color;
    [DataMember] public double[] vehicle_box;
    [DataMember] public long? track_id;
}
[DataContract] public class Event
{
    [DataMember] public string id;
    [DataMember] public long seq;
    [DataMember] public string ts;
    [DataMember] public string camera_id;
    [DataMember] public string plate_text;
    [DataMember] public string plate_status;
    [DataMember] public string vehicle_type;
}
[DataContract] public class Picture
{
    [DataMember(EmitDefaultValue = false)] public string camera_id;
    [DataMember(EmitDefaultValue = false)] public long ts_ms;
    [DataMember(EmitDefaultValue = false)] public bool? detail;
    [DataMember] public string image_base64;
}

public class ApiException : Exception
{
    public readonly int Status;
    public readonly string Code;
    public readonly int RetryAfter;              // seconds, 0 = not given
    public ApiException(int status, Error error, int retryAfter)
        : base("HTTP " + status + " " + (error == null ? "no_json: not an answer of the API" : error.code + ": " + error.message))
    {
        Status = status;
        Code = error == null ? "no_json" : error.code;
        RetryAfter = retryAfter;
    }
}

public static class Api
{
    static readonly string Base = (Environment.GetEnvironmentVariable("ANPR_URL") ?? "http://127.0.0.1:8090").TrimEnd('/');
    static readonly HttpClient Http = NewClient();     // one for the whole program: keeps connections open

    static HttpClient NewClient()
    {
        // One connection for each camera; .NET Framework would open only two in all.
        var handler = new HttpClientHandler { MaxConnectionsPerServer = 256 };
        var client = new HttpClient(handler) { Timeout = TimeSpan.FromSeconds(30) };
        client.DefaultRequestHeaders.Add("X-API-Key", Environment.GetEnvironmentVariable("ANPR_KEY") ?? "");
        client.DefaultRequestHeaders.ExpectContinue = false;   // saves a round trip on .NET Framework
        return client;
    }

    /// One call; returns the JSON answer or throws ApiException.
    public static async Task<Answer> Call(HttpMethod method, string path, Picture body = null)
    {
        using (var request = new HttpRequestMessage(method, Base + path))
        {
            if (body != null)
                request.Content = new StringContent(ToJson(body), Encoding.UTF8, "application/json");
            using (var response = await Http.SendAsync(request))
            {
                var answer = FromJson(await response.Content.ReadAsByteArrayAsync());
                if (response.IsSuccessStatusCode && answer != null && answer.ok) return answer;
                var retry = response.Headers.RetryAfter;
                throw new ApiException((int)response.StatusCode, answer == null ? null : answer.error,
                    retry != null && retry.Delta.HasValue ? (int)retry.Delta.Value.TotalSeconds : 0);
            }
        }
    }

    static string ToJson(Picture body)
    {
        using (var stream = new MemoryStream())
        {
            new DataContractJsonSerializer(typeof(Picture)).WriteObject(stream, body);
            return Encoding.UTF8.GetString(stream.ToArray());
        }
    }

    static Answer FromJson(byte[] json)
    {
        try
        {
            using (var stream = new MemoryStream(json))
                return (Answer)new DataContractJsonSerializer(typeof(Answer)).ReadObject(stream);
        }
        catch (SerializationException)
        {
            return null;                         // not from the API, e.g. the error page of a proxy
        }
    }
}

/// Sends the pictures of one camera; store(event) is called once for every vehicle.
public class LiveCamera
{
    readonly string cameraId;
    readonly Action<Event> store;
    long? lastSeq;                               // highest "seq" you have stored for this camera
    bool missed;                                 // there may be events you have not got yet
    int failures;

    public LiveCamera(string cameraId, Action<Event> store, long? lastSeq = null)
    {
        this.cameraId = cameraId;
        this.store = store;
        this.lastSeq = lastSeq;
        missed = lastSeq != null;
    }

    /// Sends one picture. null = it failed; go on with the newest picture, not this one.
    public async Task<Answer> Send(byte[] jpeg, DateTimeOffset taken)
    {
        string reason;
        int wait = 0;
        try
        {
            if (lastSeq == null)                 // first start: only what happens from now on
            {
                var newest = await Api.Call(HttpMethod.Get, "/v1/events?camera_id=" + cameraId + "&limit=1");
                lastSeq = newest.events.Length > 0 ? newest.events[0].seq : 0;
            }
            var answer = await Api.Call(HttpMethod.Post, "/v1/live", new Picture
            {
                camera_id = cameraId,
                ts_ms = taken.ToUnixTimeMilliseconds(),
                image_base64 = Convert.ToBase64String(jpeg)
            });
            if (missed || answer.frame == 1) await CatchUp();   // 1: the camera or the server has started anew
            Keep(answer.events);
            missed = false;
            failures = 0;
            return answer;
        }
        catch (ApiException e)
        {
            if (e.Code == "invalid_image")       // this picture cannot be used, the next one can
            {
                Console.WriteLine("picture skipped: " + e.Message);
                return null;
            }
            if (e.Status != 429 && e.Status < 500) throw;   // wrong key, wrong request: waiting does not help
            reason = e.Message;
            wait = e.RetryAfter;
        }
        catch (HttpRequestException e) { reason = e.Message; }      // no connection, or it broke
        catch (IOException e) { reason = e.Message; }
        catch (TaskCanceledException) { reason = "no answer within 30 s"; }
        missed = true;
        failures++;
        if (wait <= 0) wait = Math.Min(1 << Math.Min(failures, 5), 30);
        Console.WriteLine("waiting " + wait + " s: " + reason);
        await Task.Delay(TimeSpan.FromSeconds(wait));
        return null;
    }

    void Keep(Event[] events)
    {
        foreach (var e in events.OrderBy(x => x.seq))
        {
            if (e.seq <= lastSeq) continue;      // stored already
            store(e);
            lastSeq = e.seq;
        }
    }

    /// Fetches the events of answers that never arrived.
    async Task CatchUp()
    {
        while (true)
        {
            var page = await Api.Call(HttpMethod.Get, "/v1/events?camera_id=" + cameraId + "&after=" + lastSeq);
            if (page.events.Length == 0) return;
            Keep(page.events);
        }
    }

    /// Ends the live camera now instead of 60 s after the last picture.
    public async Task Finish()
    {
        try { await Api.Call(HttpMethod.Delete, "/v1/live/" + cameraId); }
        catch (ApiException e) { if (e.Status != 404) throw; }   // 404: it has ended already
        await CatchUp();
    }
}

public static class Program
{
    const int Fps = 5;                           // pictures per second and camera: 4 to 10

    /// Here you write to your database; make e.id the unique key.
    static void Store(Event e)
    {
        Console.WriteLine("EVENT " + e.id + " " + e.ts + " " + e.camera_id + " " + e.plate_text + " " + e.plate_status + " " + e.vehicle_type);
    }

    static async Task Run(string[] args)
    {
        if (args.Length == 1 && args[0] == "me")
        {
            var me = await Api.Call(HttpMethod.Get, "/v1/me");
            Console.WriteLine(me.role + " " + (me.company == null ? "" : me.company.id + " " + me.company.name));
        }
        else if (args.Length == 2 && args[0] == "detect")
        {
            var picture = Convert.ToBase64String(File.ReadAllBytes(args[1]));
            var answer = await Api.Call(HttpMethod.Post, "/v1/detect", new Picture { image_base64 = picture, detail = false });
            foreach (var r in answer.results)
                Console.WriteLine(r.status + " " + r.plate + " " + r.confidence + " " + r.vehicle + " " + r.color
                    + " [" + string.Join(", ", r.plate_box ?? new double[0]) + "]");
        }
        else if (args.Length == 3 && args[0] == "live")
        {
            var camera = new LiveCamera(args[1], Store);
            foreach (var file in Directory.GetFiles(args[2], "*.jpg").OrderBy(x => x, StringComparer.Ordinal))
            {
                // With a real camera: take its newest picture here, never one from a queue.
                var taken = DateTimeOffset.UtcNow;
                var answer = await camera.Send(File.ReadAllBytes(file), taken);
                if (answer != null)              // draw these boxes over the picture
                    Console.WriteLine(answer.frame + " " + string.Join(", ", answer.results.Select(r => r.track_id + " " + r.plate + " " + r.status)));
                var rest = TimeSpan.FromSeconds(1.0 / Fps) - (DateTimeOffset.UtcNow - taken);
                if (rest > TimeSpan.Zero) await Task.Delay(rest);
            }
            await camera.Finish();
        }
        else
        {
            throw new ArgumentException("usage: detect_and_live me | detect <picture> | live <camera id> <folder>");
        }
    }

    public static int Main(string[] args)
    {
        try
        {
            Run(args).GetAwaiter().GetResult();
            return 0;
        }
        catch (Exception e)
        {
            Console.Error.WriteLine("failed: " + e.Message);
            return 1;
        }
    }
}
```

**Python** (file `detect_and_live.py`)

```python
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
```

**JavaScript** (file `detect_and_live.js`)

```js
// ANPR API in JavaScript (Node.js 18 or newer, no packages): read one picture, or follow the
// running video of a camera. Set ANPR_URL and ANPR_KEY, then:
//
//   node detect_and_live.js me
//   node detect_and_live.js detect car.jpg
//   node detect_and_live.js live gate-1 folder-with-jpegs
const { readFile, readdir } = require("node:fs/promises");
const { join } = require("node:path");

const BASE = (process.env.ANPR_URL ?? "http://127.0.0.1:8090").replace(/\/+$/, "");
const KEY = process.env.ANPR_KEY ?? "";
const FPS = 5; // pictures per second and camera: 4 to 10

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

class ApiError extends Error {
  constructor(status, code, message, retryAfter = 0) {
    super(status ? `HTTP ${status} ${code}: ${message}` : message);
    this.status = status; // 0 = no answer at all
    this.code = code;
    this.retryAfter = retryAfter; // seconds, 0 = not given
  }
}

// One call; returns the JSON answer or throws ApiError. fetch keeps the connection open.
async function call(method, path, body) {
  let res, text;
  try {
    res = await fetch(BASE + path, {
      method,
      headers: { "X-API-Key": KEY, ...(body && { "Content-Type": "application/json" }) },
      body: body && JSON.stringify(body),
      signal: AbortSignal.timeout(30_000),
    });
    text = await res.text(); // read it all, or the connection cannot be used again
  } catch (e) {
    throw new ApiError(0, "", `no connection: ${e.cause?.message ?? e.message}`);
  }
  let answer = {};
  try {
    answer = JSON.parse(text);
  } catch {
    // the error page of a proxy, for example
  }
  if (res.ok && answer.ok) return answer;
  const { code, message } = answer.error ?? { code: "no_json", message: "not an answer of the API" };
  throw new ApiError(res.status, code, message, Number(res.headers.get("retry-after")) || 0);
}

// Reads the plates in one picture.
async function detect(file) {
  const picture = (await readFile(file)).toString("base64");
  return (await call("POST", "/v1/detect", { image_base64: picture, detail: false })).results;
}

// Sends the pictures of one camera; store(event) is called once for every vehicle.
class LiveCamera {
  constructor(cameraId, store, lastSeq = null) {
    this.cameraId = cameraId;
    this.store = store;
    this.lastSeq = lastSeq; // highest "seq" you have stored for this camera
    this.missed = lastSeq !== null; // there may be events you have not got yet
    this.failures = 0;
  }

  // Sends one picture. null = it failed; go on with the newest picture, not this one.
  async send(jpeg, tsMs) {
    try {
      if (this.lastSeq === null) {
        // first start: only what happens from now on
        const { events } = await call("GET", `/v1/events?camera_id=${this.cameraId}&limit=1`);
        this.lastSeq = events.length ? events[0].seq : 0;
      }
      const answer = await call("POST", "/v1/live", {
        camera_id: this.cameraId, ts_ms: tsMs, image_base64: jpeg.toString("base64"),
      });
      if (this.missed || answer.frame === 1) await this.catchUp(); // 1: camera or server started anew
      await this.keep(answer.events);
      this.missed = false;
      this.failures = 0;
      return answer;
    } catch (e) {
      if (e.code === "invalid_image") {
        console.log("picture skipped:", e.message); // the next one can be fine
        return null;
      }
      const passing = e.status === 0 || e.status === 429 || e.status >= 500;
      if (!passing) throw e; // wrong key, wrong request: waiting does not help
      this.missed = true;
      this.failures += 1;
      const wait = e.retryAfter || Math.min(2 ** this.failures, 30);
      console.log(`waiting ${wait} s: ${e.message}`);
      await sleep(wait * 1000);
      return null;
    }
  }

  async keep(events) {
    for (const event of [...events].sort((a, b) => a.seq - b.seq)) {
      if (event.seq <= this.lastSeq) continue; // stored already
      await this.store(event);
      this.lastSeq = event.seq;
    }
  }

  // Fetches the events of answers that never arrived.
  async catchUp() {
    for (;;) {
      const { events } = await call("GET", `/v1/events?camera_id=${this.cameraId}&after=${this.lastSeq}`);
      if (!events.length) return;
      await this.keep(events);
    }
  }

  // Ends the live camera now instead of 60 s after the last picture.
  async finish() {
    try {
      await call("DELETE", `/v1/live/${this.cameraId}`);
    } catch (e) {
      if (e.status !== 404) throw e; // 404: it has ended already
    }
    await this.catchUp();
  }
}

// Here you write to your database; make event.id the unique key.
async function store(event) {
  console.log("EVENT", event.id, event.ts, event.camera_id, event.plate_text, event.plate_status, event.vehicle_type);
}

async function main([command, ...args]) {
  if (command === "me" && args.length === 0) {
    const me = await call("GET", "/v1/me");
    console.log(me.role, me.company, me.limits);
  } else if (command === "detect" && args.length === 1) {
    for (const r of await detect(args[0])) {
      console.log(r.status, r.plate, r.confidence, r.vehicle, r.color, r.plate_box);
    }
  } else if (command === "live" && args.length === 2) {
    const [cameraId, folder] = args;
    const camera = new LiveCamera(cameraId, store);
    const names = (await readdir(folder)).filter((n) => /\.jpe?g$/i.test(n)).sort();
    for (const name of names) {
      // With a real camera: take its newest picture here, never one from a queue.
      const started = Date.now();
      const answer = await camera.send(await readFile(join(folder, name)), started);
      if (answer) {
        // draw these boxes over the picture
        console.log(answer.frame, answer.results.map((r) => [r.track_id, r.plate, r.status].join(" ")));
      }
      await sleep(Math.max(0, 1000 / FPS - (Date.now() - started)));
    }
    await camera.finish();
  } else {
    throw new Error("usage: detect_and_live.js me | detect <picture> | live <camera id> <folder>");
  }
}

main(process.argv.slice(2)).catch((e) => {
  console.error("failed:", e.message);
  process.exitCode = 1;
});
```

**curl** (file `detect_and_live.sh`)

```bash
#!/usr/bin/env bash
# ANPR API with curl (Linux, macOS, Git Bash): read one picture, or send the pictures of a folder
# as the running video of a camera. Set ANPR_URL and ANPR_KEY, then:
#
#   bash detect_and_live.sh me
#   bash detect_and_live.sh detect car.jpg
#   bash detect_and_live.sh live gate-1 folder-with-jpegs
#
# For trying things out: every curl opens a new connection, so this is slower than a real client.
set -u
url="${ANPR_URL:-http://127.0.0.1:8090}"
key="X-API-Key: ${ANPR_KEY:?set ANPR_KEY to your API key}"

case "${1:-}" in
me)
  curl -sS -H "$key" "$url/v1/me"
  ;;
detect)
  printf '{"detail": false, "image_base64": "%s"}' "$(base64 < "$2" | tr -d '\r\n')" |
    curl -sS -H "$key" -H "Content-Type: application/json" --data-binary @- "$url/v1/detect"
  ;;
live)
  headers=$(mktemp) && answer=$(mktemp) || exit 1
  trap 'rm -f "$headers" "$answer"' EXIT
  for picture in "$3"/*.jpg; do
    status=$(curl -sS -m 30 -D "$headers" -o "$answer" -w '%{http_code}' \
      -H "$key" -H "Content-Type: image/jpeg" --data-binary "@$picture" "$url/v1/live?camera_id=$2") || status=000
    case "$status" in
      200) cat "$answer"; echo ;;
      000 | 429 | 5??) # wait as long as the server asks for, else 2 s, and go on with the next picture
        wait=$(tr -d '\r' < "$headers" | awk 'tolower($1) == "retry-after:" { print $2 }')
        echo "status $status, waiting ${wait:-2} s"
        sleep "${wait:-2}"
        ;;
      *) # this picture cannot be used, or: wrong key, wrong request, waiting does not help
        cat "$answer"; echo
        grep -q invalid_image "$answer" || exit 1
        ;;
    esac
    sleep 0.1
  done
  curl -sS -X DELETE -H "$key" "$url/v1/live/$2"
  ;;
*)
  echo "usage: detect_and_live.sh me | detect <picture> | live <camera id> <folder>" >&2
  exit 1
  ;;
esac
```

Notes:

* **C#:** the file uses only the .NET class library. On **.NET Framework 4.8** the code is the same; add references to
  `System.Net.Http` and `System.Runtime.Serialization`. Any C# version from 5 on will do.
* **Python:** `pip install requests`; video files and `rtsp://` addresses also need `pip install opencv-python`. Use one
  `requests.Session` for each camera thread.
* **JavaScript:** Node.js 18 or newer, no packages.
* **curl:** for trying things out. It does not fetch missed events. In the Windows command prompt write `%ANPR_KEY%` instead of `$ANPR_KEY`.

## 5. Cameras the server reads itself

When the ANPR server can reach the camera or your recorder over the network, give it the stream address and send no pictures at all:

```bash
curl -s -X POST -H "X-API-Key: $ANPR_KEY" -H "Content-Type: application/json" "$ANPR_URL/v1/cameras" \
  -d '{"id": "gate-2", "name": "Exit gate", "url": "rtsp://user:password@203.0.113.20:554/stream1", "fps": 6}'
```

* Allowed addresses: `rtsp://` (video over TCP), `http://` and `https://` (MJPEG or HLS). The server calls the camera, not the
  other way round. Cameras in private networks (such as `192.168.x.x`) work only when the operator has allowed it for you.
* With `https://` the video is encrypted, but the certificate is not checked: cameras make their own.
* Choose a stream with at most 3840 x 2160 pixels. Larger pictures are scaled down, and those with more than about twice as many
  pixels are refused.
* `GET /v1/cameras/gate-2` shows whether it runs: `camera.status.state.state` is `streaming`, or there is a `last_error`.
* The pictures the server analyses count against your pictures per day, like those you send. When they are used up, `camera.paused` is
  `"daily_limit"` and the camera waits until midnight, server time.
* You can register up to 100 cameras, or as many as the operator has set for you.
* `GET /v1/cameras/gate-2/frame.jpg` is the last picture with boxes, `/v1/cameras/gate-2/mjpeg` the running preview.
* `PATCH /v1/cameras/gate-2` changes settings, `POST .../stop` and `.../start` switch it, `DELETE /v1/cameras/gate-2` removes it.

The vehicles come as [events](#6-getting-the-events), by polling or by webhook.

## 6. Getting the events

You need this for cameras the server reads itself, and for whatever a lost `/v1/live` answer contained.

### By asking (polling)

```bash
curl -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/events?after=1042&limit=500"
```

```json
{"ok": true, "events": [{"id": "evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c", "seq": 1043, "plate_text": "KA05MN1234"}], "next_after": 1043}
```

You get the events after that number, oldest first. Store them, save `next_after` and ask again with it: at once while events
come, otherwise after 1 or 2 seconds. Begin with `after=0` for everything that is stored, or with the `seq` of the newest event
(`GET /v1/events?limit=1`) for everything from now on. Nothing is lost when your program was off for a while, as long as the operator keeps the events.

Without `after` the newest events come first, with filters for searching: `camera_id`, `plate` (`KA05*` finds all that begin
so), `from`, `to`, `vehicle_type`, `color`, `confirmed_only`, `limit`, and `before` for the next page.

### By webhook

The server calls your address for every confirmed plate:

```bash
curl -s -X POST -H "X-API-Key: $ANPR_KEY" -H "Content-Type: application/json" "$ANPR_URL/v1/webhooks" \
  -d '{"url": "https://vms.example.com/hooks/anpr", "events": ["plate", "alert"]}'
```

```json
{
  "ok": true,
  "endpoint": {
    "id": "wh_7c1e", "source": "api", "company": "acme", "url": "https://vms.example.com/hooks/anpr",
    "events": ["plate", "alert"], "cameras": [], "signed": true, "delivered": 0, "failed_attempts": 0, "dead": 0,
    "consecutive_failures": 0, "last_success_ms": null, "last_failure_ms": null, "last_error": null
  },
  "secret": "q3v8...kept-by-you"
}
```

**Save the `secret` now; it is not shown again.** (You can also send your own as `"secret"`.) Then send yourself a test:
`POST /v1/webhooks/wh_7c1e/test`.

* You get a `POST` with one event as JSON body, the same object as in `GET /v1/events`. The header `X-ANPR-Event` says what it is:
  `plate` (a confirmed plate), `alert` (a plate from your watch list, in addition to `plate`) or `test`.
* Answer with any status 200 to 299 within 5 seconds and do slow work afterwards. Otherwise the server tries again after 2, 4, 8, ... seconds,
  10 times in all (about 17 minutes).
* The same event can come twice and events can come in another order. Use `id` together with `X-ANPR-Event` as the unique key, because a
  plate from your watch list comes as `plate` and as `alert` with the same `id`; use `ts_ms` for the order.
* Vehicles without a confirmed plate are not sent. If you need them too, use polling.

**Check the signature** before you believe a call. `X-ANPR-Signature` is `sha256=` and the HMAC-SHA256 of
`<X-ANPR-Timestamp>.<body>` with your secret, in lowercase hex. Use the body bytes exactly as they arrived, before any JSON parsing, and
refuse timestamps more than 5 minutes off.

**C#**

```csharp
using System;
using System.Security.Cryptography;
using System.Text;

public static class AnprWebhook
{
    public static bool IsValid(string secret, string timestamp, string signature, byte[] body)
    {
        long ms;
        if (!long.TryParse(timestamp, out ms) || signature == null) return false;
        if (Math.Abs(DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() - ms) > 5 * 60 * 1000) return false;
        var head = Encoding.UTF8.GetBytes(timestamp + ".");
        var data = new byte[head.Length + body.Length];
        head.CopyTo(data, 0);
        body.CopyTo(data, head.Length);
        string expected;
        using (var hmac = new HMACSHA256(Encoding.UTF8.GetBytes(secret)))
            expected = "sha256=" + BitConverter.ToString(hmac.ComputeHash(data)).Replace("-", "").ToLowerInvariant();
        if (signature.Length != expected.Length) return false;
        var difference = 0;                      // always compare everything: takes the same time
        for (var i = 0; i < expected.Length; i++) difference |= expected[i] ^ signature[i];
        return difference == 0;
    }
}
```

**Python**

```python
import hashlib
import hmac
import time


def is_valid(secret: str, timestamp: str, signature: str, body: bytes) -> bool:
    if not timestamp.isdigit() or abs(time.time() * 1000 - int(timestamp)) > 5 * 60 * 1000:
        return False
    expected = "sha256=" + hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected.encode(), signature.encode())
```

**JavaScript**

```js
const crypto = require("node:crypto");

function isValid(secret, timestamp, signature, body) { // body: Buffer, exactly as received
  if (!(Math.abs(Date.now() - Number(timestamp)) <= 5 * 60 * 1000)) return false;
  const hash = crypto.createHmac("sha256", secret).update(`${timestamp}.`).update(body).digest("hex");
  const expected = Buffer.from(`sha256=${hash}`);
  const given = Buffer.from(signature ?? "");
  return given.length === expected.length && crypto.timingSafeEqual(given, expected);
}
```

`GET /v1/webhooks` shows how your deliveries go (`delivered`, `dead`, `last_error`), `DELETE /v1/webhooks/{id}` removes one. Like cameras,
webhook addresses in private networks need the operator's permission. While your access is switched off nothing is sent.

## 7. Errors

Every error is JSON with a matching HTTP status:

```json
{"ok": false, "error": {"code": "rate_limited", "message": "too many calls in this minute"}}
```

Decide by the status and `code`; `message` is for people and may change.

| Status | `code` | What to do |
|---|---|---|
| 400 | `bad_request` | The request cannot be read: broken JSON, text where a number belongs, no picture, bad base64. Fix it; the same call fails again. |
| 401 | `unauthorized` | Key missing or wrong. Stop and check the key. |
| 403 | `company_disabled`, `company_expired` | Your access is switched off or has ended. Stop and contact the operator. |
| 403 | `forbidden` | This path is not open to companies, or the host of `image_url` was not found or is not allowed. |
| 404 | `not_found` | Does not exist, or is not yours. |
| 405 | `method_not_allowed` | The address does not take this method, for example GET instead of POST. |
| 408 | `timeout` | The picture took longer than 60 seconds to arrive. Send a smaller one. |
| 409 | `conflict` | A camera with this id exists already, or the server reads the camera with this name itself. |
| 413 | `too_large` | Picture too large. Send a smaller one. |
| 415 | `unsupported_media_type` | Set `Content-Type`: `application/json`, `multipart/form-data` or `image/jpeg`. |
| 422 | `invalid_image` | The picture cannot be decoded, or its size is [not allowed](#8-limits). Skip it and go on with the next. |
| 422 | `invalid` | A value is not allowed; `message` says which. Fix the request. |
| 429 | `rate_limited` | Too many calls in this minute. Wait `Retry-After` seconds. If it happens often, send fewer pictures or ask for a higher limit. |
| 429 | `daily_limit` | The pictures for today are used up; it goes on at midnight, server time. `Retry-After` can be hours: tell your user. |
| 429 | `camera_limit` | Too many cameras at the same time (your registered and your live cameras together). End one or ask for more. |
| 500 | `internal` | A fault in the server. Try again after a few seconds; if it stays, tell the operator. |
| 503 | `busy` | The server has more work than it can queue. Wait `Retry-After` seconds, then send the newest picture. |
| 503 | `no_frame` | A camera the server reads has no picture yet, or cannot be reached (`frame.jpg`, `snapshot`). Look at its `last_error`. |

* 429 and 503 carry the header `Retry-After` in seconds. Wait at least that long.
* No connection, a timeout, or 502 and 504 from a proxy: wait 2 seconds, then 4, 8, up to 30, and go on. Do not send the old
  picture again, send the newest; then fetch missed events with `after`.
* All other errors stay the same however often you repeat the call.

## 8. Limits

| What | Limit |
|---|---|
| Calls per minute, pictures per day, cameras | set by the operator, see `GET /v1/me` |
| Size of one request | 25 MB, unless the operator has changed it |
| Picture | JPEG or PNG (also BMP and WebP); each side 16 to 8192 pixels, at most 40 million pixels in all |
| Live camera | ends 60 seconds after its last picture |
| Cameras the server reads itself | up to 100, at most 3840 x 2160 pixels and 15 pictures per second |
| `GET /v1/events` | 50 events by default, at most 500 for each call |
| Time to answer | usually well under a second; set your timeout to 30 seconds |

## 9. What makes a camera good for number plates

Most unread plates are a matter of the camera, not of the software.

* **Size:** the plate must be about **100 pixels wide** in the picture you send, two-line plates of motorcycles 130. A car plate is 50 cm wide,
  so a picture 1920 pixels wide may show at most about 9.6 m of road, 1280 pixels 6.4 m. Zoom in, or use a camera for each lane.
* **Angle:** at most about 30 degrees from the side and from above.
* **Shutter:** 1/1000 s or shorter for moving traffic, 1/500 s at a gate. Never leave it on automatic without a limit: at night it goes to 1/25 s and every plate is blurred.
* **Night:** a short shutter needs light: infrared or white light on the place where plates are read. Indian plates reflect strongly. When the plate is
  a white rectangle at night, reduce the infrared light or the exposure.
* **Picture:** sharp at the distance of the plate, little compression, wide dynamic range (WDR) off or low.
* **Test:** save one picture of a moving vehicle by day and one by night. If you cannot read the plate yourself, neither can the software.

## 10. All calls

| Call | Purpose |
|---|---|
| `GET /v1/me` | your company, limits and today's use |
| `POST /v1/detect` | read one picture |
| `POST /v1/live` | one picture of a running video |
| `GET /v1/live`, `GET /v1/live/{camera_id}` | your live cameras |
| `GET /v1/live/{camera_id}/frame.jpg` | last picture with boxes |
| `DELETE /v1/live/{camera_id}` | end a live camera, get its last events |
| `GET /v1/cameras`, `POST /v1/cameras` | list or add cameras the server reads itself |
| `GET`, `PATCH`, `DELETE /v1/cameras/{id}` | show, change, remove one |
| `POST /v1/cameras/{id}/start`, `/stop`, `/snapshot` | switch it; read its current picture now |
| `GET /v1/cameras/{id}/frame.jpg`, `/mjpeg` | last picture, running preview |
| `GET /v1/events`, `GET /v1/events/{id}` | stored vehicles |
| `GET /v1/events/stream` | events as they happen (Server-Sent Events) |
| `GET /v1/stats?from=&to=` | numbers for a period |
| `GET /v1/watchlist`, `POST /v1/watchlist`, `DELETE /v1/watchlist/{id}` | plates you want an `alert` for |
| `GET /v1/webhooks`, `POST /v1/webhooks`, `DELETE /v1/webhooks/{id}` | your webhooks |
| `POST /v1/webhooks/{id}/test`, `POST /v1/webhooks/test` | send a test to one or all |
| `GET /media/...` | pictures of events |

All members of all answers are in the [OpenAPI description](https://anpr.example.com/v1/openapi.json); you can load it into
Postman, Swagger UI or a code generator.
