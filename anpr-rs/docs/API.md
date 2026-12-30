# ANPR HTTP API v1: reference

**You are a developer at a VMS company and received a base URL and a key?** Read
[`VMS_API.md`](VMS_API.md) (the same guide is served at `/docs`): it is shorter and has complete
programs. This document describes everything, also what only the operator of the server may do.
The machine-readable description of the company part is served at `/v1/openapi.json`.

The `anpr` service exposes a JSON-over-HTTP API for:

* reading plates in images you upload (`POST /v1/detect`),
* following the running video of a camera, picture by picture (`POST /v1/live`),
* managing cameras the server reads itself,
* querying stored vehicle/plate events,
* receiving events in real time, either by Server-Sent Events (SSE) or by
  signed webhooks,
* managing companies, their keys and limits, and the database (`/v1/admin/*`).

Contents:

1. [Conventions](#1-conventions)
2. [Authentication](#2-authentication)
3. [Errors](#3-errors)
4. [Limits](#4-limits)
5. [Client setup used in the examples](#5-client-setup-used-in-the-examples)
6. [Service endpoints](#6-service-endpoints): me, health, ready, info, docs, metrics
7. [Image analysis](#7-image-analysis): detect, live
8. [Cameras](#8-cameras)
9. [Events](#9-events)
10. [Live events (SSE)](#10-live-events-sse)
11. [Watchlist](#11-watchlist)
12. [Webhooks](#12-webhooks)
13. [Evidence images](#13-evidence-images)
14. [Object reference](#14-object-reference)
15. [Admin endpoints](#15-admin-endpoints): companies, connections, database

---

## 1. Conventions

* **Base URL:** `http://<host>:8090` directly, or `https://anpr.example.com`
  behind Caddy/nginx (see `docs/DEPLOYMENT.md`). All API paths start with `/v1`.
* **JSON:** UTF-8. Successful JSON responses carry `"ok": true`, except
  `/v1/health` and `/v1/ready`. Unknown JSON fields in requests are ignored.
* **Time:** `*_ms` fields are Unix epoch milliseconds (UTC); `ts` fields are
  RFC 3339 strings in UTC. Query parameters `from`/`to` accept epoch
  milliseconds, epoch seconds (any value below 100 000 000 000 is read as
  seconds) or RFC 3339 (`2026-12-22T08:30:00Z`; percent-encode `+` in an
  offset like `+05:30` as `%2B05:30`).
* **Plates** are normalised to upper-case letters and digits without spaces
  (`KA05MN1234`).
* **IDs:** events are `evt_<32 hex chars>`; camera ids are chosen by you
  (1-64 characters of `A-Z a-z 0-9 - _ .`); watchlist entries have integer ids.
  Cameras of a company begin with its id: `acme.gate-1` (section 2).
* **Coordinates:** event boxes are pixels `[x1, y1, x2, y2]` in the evidence
  frame; a request `roi` is normalised `[x1, y1, x2, y2]` with values 0..1.
* **Versioning:** fields may be added within v1; integrations must ignore
  unknown fields. The content of `extra` objects is diagnostic and may change.

## 2. Authentication

Every request needs an API key, except:

| Always public | Public only when configured |
|---|---|
| `GET /` and `/index.html` (dashboard page; it asks for a key) | `GET /metrics` with `[auth] metrics_public = true` |
| `GET /v1/health`, `GET /v1/ready`, `GET /docs`, `GET /v1/openapi.json` | `GET /media/...` with `[auth] media_public = true` |
| CORS preflight (`OPTIONS`) | everything, when `[auth] enabled = false` (test benches only) |

Send the key in one of these ways:

```http
X-API-Key: anpr_0f3c...
Authorization: Bearer anpr_0f3c...
GET /v1/events/stream?api_key=anpr_0f3c...      (GET requests only)
```

The query parameter exists for browser features that cannot set headers:
`<img>` tags (MJPEG, evidence images) and `EventSource` (SSE). Prefer headers
everywhere else: URLs end up in browser history and in the logs of proxies on
the way. The bundled Caddy and nginx configurations keep keys out of the logs
they write (`docs/DEPLOYMENT.md`, section 9); other proxies need the same
care.
Keys must be URL-safe (letters, digits, `-`, `_`); `anpr gen-key` produces
such keys.

There are two kinds of keys:

| | Admin key | Company key |
|---|---|---|
| Comes from | the config file (`[auth] api_keys`) or `data/api_key.txt` | made in the dashboard or with [`/v1/admin/companies`](#15-admin-endpoints); stored only as a hash |
| May call | everything | `/v1`, `/v1/me`, `/v1/detect`, `/v1/live*`, `/v1/cameras*`, `/v1/events*`, `/v1/stats`, `/v1/watchlist*`, `/v1/webhooks*`, `/media/*`; everything else answers `403 forbidden` |
| Sees | everything | only what belongs to the company; the rest answers `404` like something that does not exist |
| Limits | none | calls per minute, pictures per day, cameras, end date |

A company owns everything whose camera id starts with its id and a dot:
cameras, live cameras, events, pictures, statistics and live messages. It
may send `gate-1` or `acme.gate-1`; answers always contain `acme.gate-1`.
Watch lists are separate for each company, and the admin's list applies only to
cameras without a company.

Give each integration its own key so that you can revoke one without touching
the others; rotation of admin keys is described in `docs/DEPLOYMENT.md`. Never
give an admin key to a customer, and do not put keys into web pages served to
untrusted users: call the API from your backend instead.

Failures return `401`:

```json
{"ok": false, "error": {"code": "unauthorized", "message": "missing API key (X-API-Key header or Authorization: Bearer)"}}
{"ok": false, "error": {"code": "unauthorized", "message": "invalid API key"}}
```

A company key that is known but refused gets `403` with `company_disabled`
(switched off) or `company_expired` (its end date has passed). From then on its
registered cameras stand still, its live cameras end (vehicles that were in view are
stored) and its open streams close. When it is switched on again, its registered
cameras start by themselves.

**CORS:** browsers may call the API cross-origin from the origins listed in
`[server] cors_origins` (default `["*"]`). Methods `GET, POST, PATCH, DELETE,
OPTIONS` and any request header are allowed; preflight results are cached
for an hour.

## 3. Errors

**Every** error is JSON in one format with a matching HTTP status, also for
unknown paths, wrong methods and unreadable JSON:

```json
{"ok": false, "error": {"code": "not_found", "message": "camera 'gate9' not found"}}
```

| Status | `code` | Typical cause |
|---|---|---|
| 400 | `bad_request` | Malformed multipart/JSON, an option of the wrong type, no image, invalid base64, `image_url` unreachable or not 2xx, a time in `from` or `to` that cannot be read, PATCH body not an object |
| 401 | `unauthorized` | Missing or invalid API key |
| 403 | `forbidden` | Path not open to company keys; `image_url` disabled, or its host not found or in a network that is not allowed |
| 403 | `company_disabled`, `company_expired` | The company is switched off, or its end date has passed |
| 404 | `not_found` | Unknown path, camera, event, watchlist entry, webhook or media file; something of another company; camera not running (frame/MJPEG) |
| 405 | `method_not_allowed` | The path exists, but not for this method (header `Allow`) |
| 408 | `timeout` | The picture did not arrive completely within 60 s |
| 409 | `conflict` | Camera or company id already exists, or a new company id is still used by old cameras or events; pictures for a camera the server reads itself, or the other way round; another job on the database is running |
| 413 | `too_large` | Request larger than `max_body_mb`; `image_url` download larger than 40 MB |
| 415 | `unsupported_media_type` | `/v1/detect` or `/v1/live` with another content type |
| 422 | `invalid`, `invalid_image` | A value is not allowed; the image could not be decoded, or its size is not allowed (section 4) |
| 429 | `rate_limited` | More calls in this minute than the company may make, or 20 live views and event streams are open |
| 429 | `daily_limit` | The company's pictures for today are used up; starts again at local midnight of the server |
| 429 | `camera_limit` | The company has too many cameras at the same time (registered and live together) |
| 500 | `internal` | Unexpected failure; the message is generic and the details are in the server log |
| 503 | `busy` | More pictures are waiting than the server can queue (`[server] max_queue`), or this one has waited 10 s |
| 503 | `no_frame` | The camera has not sent a picture yet; for a snapshot also: it cannot be reached |
| 507 | `disk_full` | Not enough free space for a database backup |

`429` and `503` with one of these codes carry the header
`Retry-After` (seconds). `GET /v1/ready` answers `503 {"ready": false}`, which is
a state and not an error.

A reverse proxy in front adds its own statuses, usually with an HTML or text body: `413` from its
body limit, `429` from the nginx rate limit, `502`/`504` when the service is
down or slow. Clients should survive a body that is not JSON.

## 4. Limits

| Limit | Value | Where to change |
|---|---|---|
| Request body | 25 MB (`[server] max_body_mb`, 1-512) | anpr.toml; keep the proxy limit (`request_body max_size` / `client_max_body_size`) in step |
| Base64 overhead | JSON `image_base64` is about 33 % larger than the image | prefer multipart or a raw body for large images |
| Image formats | JPEG, PNG, BMP, WebP; EXIF orientation is applied | |
| Image size | each side 16 to 8192 pixels, at most 40 million pixels in all | |
| `image_url` download | http/https only; 5 s connect, 15 s total; 40 MB; redirects not followed; no private addresses unless `allow_private_image_url = true` | anpr.toml `[server]` |
| Event page size | `limit` default 50, maximum 500 | |
| MJPEG frame rate | `fps` 0.5-15, default 5 (per viewer) | query parameter |
| SSE buffer | about 1000 queued messages per connection; slower clients receive a `lagged` event | |
| Company limits | calls per minute, pictures per day, cameras, end date; `0` = no limit | dashboard or `PATCH /v1/admin/companies/{id}` |
| Fixed limits for each company | 20 keys, 10 webhooks, 5000 watch list entries, 20 open streams (SSE and MJPEG together); 100 registered cameras up to 3840 x 2160 and 15 fps | |
| Pictures at the same time | `[server] max_parallel` (0 = by CPU cores); up to `max_queue` (64) more wait, each at most 10 s. Companies take turns, and one company can have at most half of all places; when the queue is full, the newest picture of whoever has the most waiting gets `503 busy` | anpr.toml `[server]` |
| Live camera | ends 60 s after its last picture; at most 256 at the same time, of which one company can have half | |
| Request rate (admin keys) | the service itself has **no** rate limit for admin keys | the nginx configuration in `deploy/nginx/` limits `/v1/detect` and snapshots to 10 requests/s per client IP (burst 20); Caddy's standard build has no rate limiting |
| Webhook delivery | 5 s timeout per attempt, 10 attempts per delivery, 4 MiB payload | `[[webhooks]] timeout_ms`, `max_attempts` |

Image analysis runs on the server's CPU/GPU: each `/v1/detect` or `/v1/live`
call costs roughly the latency reported in `timing_ms.total`. The state of the queue is
in `GET /v1/admin/connections` (`load`).

## 5. Client setup used in the examples

The examples below use these variables and helpers.

**Shell (curl):**

```bash
export ANPR_URL="http://127.0.0.1:8090"          # or https://anpr.example.com
export ANPR_KEY="anpr_..."                       # your API key
```

**Python** (3.8+, `pip install requests`):

```python
import os
import requests

BASE = os.environ.get("ANPR_URL", "http://127.0.0.1:8090")
session = requests.Session()
session.headers["X-API-Key"] = os.environ["ANPR_KEY"]


def api(method, path, **kwargs):
    """Call the API; return parsed JSON (or bytes for images); raise on errors."""
    kwargs.setdefault("timeout", 60)
    r = session.request(method, BASE + path, **kwargs)
    is_json = r.headers.get("Content-Type", "").startswith("application/json")
    if r.status_code >= 400:
        err = r.json().get("error", {}) if is_json else {"code": r.status_code, "message": r.text[:200]}
        raise RuntimeError(f"HTTP {r.status_code} {err.get('code')}: {err.get('message')}")
    return r.json() if is_json else r.content
```

**JavaScript** (Node.js 18+ or a browser; both have `fetch`):

```js
const BASE = process.env.ANPR_URL ?? "http://127.0.0.1:8090";   // browser: your server URL
const KEY = process.env.ANPR_KEY;                                // browser: never hard-code keys in public pages

async function api(method, path, body, headers = {}) {
  const init = { method, headers: { "X-API-Key": KEY, ...headers } };
  if (body instanceof FormData || body instanceof Blob || body instanceof Uint8Array) {
    init.body = body;                                 // multipart or raw image
  } else if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers["Content-Type"] = "application/json";
  }
  const res = await fetch(BASE + path, init);
  const isJson = (res.headers.get("content-type") ?? "").startsWith("application/json");
  const data = isJson ? await res.json() : new Uint8Array(await res.arrayBuffer());
  if (!res.ok) {
    const err = isJson ? data.error ?? {} : { code: res.status, message: new TextDecoder().decode(data).slice(0, 200) };
    throw new Error(`HTTP ${res.status} ${err.code}: ${err.message}`);
  }
  return data;
}
```

## 6. Service endpoints

### GET /v1/me

Who this key belongs to, its limits and what was used today. The first call to
make with a new key.

```bash
curl -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/me"
```
```python
me = api("GET", "/v1/me"); print(me["role"], me["company"])
```
```js
const me = await api("GET", "/v1/me");
```

```json
{"ok": true, "role": "company",
 "company": {"id": "acme", "name": "Acme Vision"}, "key": {"id": "key_5b1f0c", "name": "Main"},
 "base_url": "https://anpr.example.com", "docs_url": "https://anpr.example.com/docs",
 "limits": {"requests_per_minute": 1200, "images_per_day": 0, "max_cameras": 4, "expires_ms": null},
 "today": {"requests": 5210, "images": 5180, "plates": 412, "errors": 3}}
```

With an admin key `role` is `admin` and `company`, `key`, `limits` and `today`
are `null`. In `limits`, `0` means no limit.

### GET /docs and GET /v1/openapi.json (public)

The guide for developers of VMS companies as a web page (it fills its examples with
the address it was opened from and never asks for a key), and the OpenAPI 3.1
description of everything a company key may call.

### GET /v1/health (public)

Whether the service runs. Use it for load-balancer and container health checks. It
always returns 200 while the HTTP server runs. Without a key (and with the key of a
company) it answers only this:

```json
{"status": "ok", "version": "1.1.0", "uptime_s": 86400}
```

With an admin key it also tells what the service runs on and with:

```bash
curl -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/health"
```
```python
print(api("GET", "/v1/health")["cameras"])
```
```js
const health = await api("GET", "/v1/health");
```

```json
{
  "status": "ok",
  "version": "1.1.0",
  "uptime_s": 86400,
  "device": "auto",
  "providers": ["cpu"],
  "host": {"cpus": 8, "total_memory_mb": 15872, "used_memory_mb": 6120, "os": "Linux 24.04 Ubuntu"},
  "models": {
    "detect_mode": "vehicle_first",
    "detector": "/opt/anpr/models/plate_dfine_s.onnx",
    "detector_classes": ["plate", "vehicle"],
    "detector_input": [640, 640],
    "detector_provider": "cpu",
    "vehicle_detector": "/opt/anpr/models/vehicle_dfine_s.onnx",
    "vehicle_detector_classes": ["car", "motorcycle", "auto_rickshaw", "tempo", "truck", "bus", "bicycle", "other"],
    "vehicle_types_from": "vehicle_detector",
    "ocr": "/opt/anpr/models/plate_ocr_lite.onnx",
    "ocr_head": "slots",
    "ocr_provider": "cpu",
    "verifier": "/opt/anpr/models/plate_verifier.onnx",
    "verifier_threshold": 0.55,
    "color": "hsv_heuristic"
  },
  "cameras": {"total": 2, "streaming": 2, "live": 1},
  "webhooks": {"endpoints": 1, "pending": 0, "delivered": 152, "dead": 0,
               "enqueued": 12, "attempts": 13, "failed_attempts": 1, "dropped": 0}
}
```

`providers` lists the execution providers compiled into the binary (`cpu`
is always last); `*_provider` is what each model actually uses.
`detect_mode` is the server default (cameras and requests can override it);
`detector` is the plate model and `vehicle_detector` the stage-1 vehicle model
(`null` when none is configured). In
`webhooks`, `pending`, `delivered` and `dead` count the rows of the delivery
queue in the database (finished rows are removed by retention), while
`enqueued`, `attempts`, `failed_attempts` and `dropped` count since the
service started. In `cameras`, `total` and `streaming` are cameras the server reads
itself, `live` those whose pictures are being sent to `/v1/live`.

### GET /v1/ready (public)

`200 {"ready": true}` once the models are loaded and the service can read
plates; `503 {"ready": false}` otherwise (OCR configured but not loaded). Use
it as a readiness probe.

```bash
curl -s -o /dev/null -w "%{http_code}\n" "$ANPR_URL/v1/ready"
```
```python
ready = requests.get(BASE + "/v1/ready", timeout=5).status_code == 200
```
```js
const ready = (await fetch(`${BASE}/v1/ready`)).ok;
```

### GET /v1

Service information: version, the public base URL the server uses for links,
the auth scheme, the endpoint list and the loaded models (same `models`
object as `/v1/health`).

```bash
curl -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1"
```
```python
info = api("GET", "/v1"); print(info["version"], info["base_url"])
```
```js
const info = await api("GET", "/v1");
```

```json
{"ok": true, "service": "anpr", "version": "1.1.0", "base_url": "https://anpr.example.com",
 "auth": "X-API-Key header or Authorization: Bearer <key>", "endpoints": ["GET /v1/health", "..."],
 "models": {"...": "..."}}
```

`base_url` is `[server] public_base_url` when set; otherwise it is derived
from the request's `Host` and `X-Forwarded-Proto` headers.

### GET /metrics

Prometheus text format (`text/plain; version=0.0.4`). Needs an admin key unless
`[auth] metrics_public = true`; metric names and alert rules are in
`docs/DEPLOYMENT.md`.

```bash
curl -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/metrics" | grep '^anpr_'
```
```python
text = api("GET", "/metrics").decode()
```
```js
const text = new TextDecoder().decode(await api("GET", "/metrics"));
```

## 7. Image analysis

### POST /v1/detect (alias POST /v1/detect/scene)

Finds vehicles and plates in one image and reads the plates. The image can be
sent in four ways:

| Content-Type | Body |
|---|---|
| `multipart/form-data` | file field `image` (or `file`) plus optional text fields from the table below |
| `application/json` | `{"image_base64": "..."}` (plain base64 or a `data:image/jpeg;base64,...` URL) or `{"image_url": "https://..."}` plus optional fields |
| `image/jpeg`, `image/png`, ... or `application/octet-stream` | the raw image bytes; options go into the address (`?detail=false&roi=0,0.3,1,1`) |

The answer has the short list `results` (one entry per vehicle, enough for most
integrations) and the long object `scene`; `"detail": false` leaves `scene` out.

Optional fields:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `camera_id` | string | `"api"`; for a company `"<its id>.upload"` | Label stored as `source` in the scene and as `camera_id` of saved events |
| `ocr` | bool | `true` | Read the plates (false: detection only) |
| `plate_conf` | number | `[detect] plate_conf` | Plate detector threshold for this request |
| `vehicle_conf` | number | `[detect] vehicle_conf` | Vehicle detector threshold for this request |
| `detect_mode` | `"vehicle_first"` or `"full_frame"` | `[detect] mode` | How plates are searched for this request (see below) |
| `roi` | `[x1,y1,x2,y2]` (0..1) | whole image | Only analyse this region (ignored if smaller than 32 px); in multipart send `0.1,0.2,0.9,1.0` |
| `annotate` | bool | `false` | Save the image and an annotated copy; their URLs are returned in `image` |
| `save` | bool | `false` | Like `annotate`, and also store one event per detected vehicle (`source: "api"`) |
| `detail` | bool | `true` | `false`: without the long `scene` object |

Multipart booleans accept `1/true/yes/on`.

Detection modes:

* `vehicle_first` (default): vehicles are found first, then plates are
  searched **only inside the vehicles**, so signs, shirts, walls and road
  texture can never become a plate. Small, far vehicles are packed into one
  model input and enlarged, which finds plates a whole-frame pass misses.
  Every plate in the result belongs to a vehicle (`vehicle_index`).
* `full_frame`: one pass over the whole image. Use it for close-up gate
  cameras where the plate fills the frame and the vehicle is not fully in
  view, or for plate-only crops.

```bash
# multipart upload
curl -s -H "X-API-Key: $ANPR_KEY" -F "image=@car.jpg" -F "annotate=true" "$ANPR_URL/v1/detect"

# raw body
curl -s -H "X-API-Key: $ANPR_KEY" -H "Content-Type: image/jpeg" --data-binary @car.jpg "$ANPR_URL/v1/detect"

# JSON with base64 (GNU base64; on macOS use: base64 -i car.jpg)
printf '{"image_base64":"%s","roi":[0,0.3,1,1]}' "$(base64 -w0 car.jpg)" |
  curl -s -H "X-API-Key: $ANPR_KEY" -H "Content-Type: application/json" --data-binary @- "$ANPR_URL/v1/detect"

# JSON with a URL the server downloads (if allowed)
curl -s -H "X-API-Key: $ANPR_KEY" -H "Content-Type: application/json" \
  -d '{"image_url":"https://images.example.com/frame.jpg"}' "$ANPR_URL/v1/detect"
```

```python
import base64

with open("car.jpg", "rb") as f:
    res = api("POST", "/v1/detect", files={"image": ("car.jpg", f, "image/jpeg")},
              data={"annotate": "true", "camera_id": "upload"})
for r in res["results"]:
    print(r["plate"], r["status"], r["confidence"], r["vehicle"])

# JSON + base64
with open("car.jpg", "rb") as f:
    b64 = base64.b64encode(f.read()).decode()
res = api("POST", "/v1/detect", json={"image_base64": b64, "roi": [0, 0.3, 1, 1]})
```

```js
// Node 18+: multipart from a file
import { readFile } from "node:fs/promises";
const form = new FormData();
form.append("image", new Blob([await readFile("car.jpg")], { type: "image/jpeg" }), "car.jpg");
form.append("annotate", "true");
const res = await api("POST", "/v1/detect", form);
console.log(res.results.map((r) => [r.plate, r.status]));

// Browser: from an <input type="file">
// const form = new FormData(); form.append("image", input.files[0]);
// const res = await api("POST", "/v1/detect", form);
```

Response:

```json
{
  "ok": true,
  "results": [{
    "plate": "KA05MN1234", "status": "read", "confidence": 0.95, "state": "KA", "state_name": "Karnataka",
    "plate_box": [702, 690, 902, 742],
    "vehicle": "car", "vehicle_confidence": 0.93, "color": "white", "vehicle_box": [412, 220, 1240, 890]
  }],
  "timing_ms": {"decode": 6.2, "detect": 48.0, "verify": 2.9, "ocr": 38.5, "total": 101.7},
  "image": {"full_url": "/media/upload/20261223/083001123_evt_9b2e..._full.jpg",
            "annotated_url": "/media/upload/20261223/083001123_evt_9b2e..._annotated.jpg"},
  "scene": {
    "schema_version": 1,
    "timestamp": "2026-12-23T08:30:01.123Z",
    "ts": 1798014601.123,
    "source": "upload",
    "image": {"width": 1920, "height": 1080},
    "counts": {"vehicles": 1, "plates": 1, "plates_read": 1, "plates_rejected": 0},
    "vehicles": [{
      "vehicle_index": 0,
      "vehicle_id": "v0",
      "vehicle_type": "car",
      "vehicle_type_source": "detector",
      "vehicle_type_conf": 0.93,
      "vehicle_conf": 0.93,
      "vehicle_color": {"name": "white", "hex": "#E4E6E8", "share": 0.61, "source": "hsv_heuristic"},
      "vehicle_color_name": "white",
      "vehicle_bbox": {"x1": 412, "y1": 220, "x2": 1240, "y2": 890, "width": 828, "height": 670,
                       "cx": 826.0, "cy": 555.0, "x1_norm": 0.2146, "y1_norm": 0.2037, "x2_norm": 0.6458,
                       "y2_norm": 0.8241, "x1_pct": 21.46, "y1_pct": 20.37, "x2_pct": 64.58, "y2_pct": 82.41},
      "plate": {"...": "same object as in plates[]"},
      "plates": [{"...": "..."}]
    }],
    "plates": [{
      "plate_conf": 0.88,
      "plate_bbox": {"x1": 702, "y1": 690, "x2": 902, "y2": 742, "...": "..."},
      "plate_text": "KA05MN1234",
      "plate_text_raw": "KA05MN1234",
      "ocr_conf": 0.95,
      "ocr_min_char_prob": 0.81,
      "valid_format": true,
      "read_status": "read",
      "verifier_score": 0.97,
      "plate_format": "standard",
      "state_code": "KA",
      "state_name": "Karnataka",
      "rto_code": "KA05",
      "vehicle_index": 0
    }],
    "timings_ms": {"decode_ms": 6.2, "detect_ms": 48.0, "vehicle_ms": 21.5, "plate_ms": 26.5, "verify_ms": 2.9, "ocr_ms": 38.5, "color_ms": 1.1, "total_ms": 96.7},
    "notes": []
  }
}
```

(Values are illustrative; `"..."` marks content shortened for this guide.)

Reading `results`: see [Result](#result). Reading `scene`:

* Trust plates whose `read_status` is `read`: OCR confidence, character
  probabilities and Indian plate format all passed. `uncertain` means text
  exists but failed a check; `unreadable` means OCR produced nothing usable;
  `not_a_plate` means the verifier rejected the box; `ocr_disabled` when
  `ocr=false`.
* `plates[]` lists every plate; `vehicles[].plate` is the best plate attached
  to that vehicle (or `null`). Plates outside any vehicle have
  `vehicle_index: null`.
* A single image cannot be confirmed the way live tracking confirms plates
  over several frames. For gates/barriers prefer `/v1/live` or cameras, or require
  `read_status == "read"` and `valid_format == true`.
* With `save=true`, the stored events carry `plate_status`
  `single_image_read` (plate read), `unconfirmed` (plate found but not read)
  or `none` (no plate).

### POST /v1/live

The running video of a camera, one picture per call. The camera needs no
registration: it starts with its first picture and ends 60 s after its last;
what it still knew is then stored as events, which come with the first answer
when the camera starts again within 24 hours. Between the calls the server
follows the vehicles, so plates are confirmed over several pictures as with
the cameras of section 8.

Body as for `/v1/detect`: JSON with `image_base64`, multipart (field `image` plus
fields), or a raw `image/*` body with the options in the query string.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `camera_id` | string | required | Your name for the camera |
| `ts_ms` | integer | now | When the picture was taken (Unix ms) |
| `detect_mode`, `roi` | | | As in `/v1/detect` |
| `save` | bool | `true` | Store finished vehicles as events with pictures |

Send 4 to 10 pictures per second and camera, each after the answer to the one
before, over one open connection. When answers take longer, leave pictures out
instead of queueing them. Complete clients that also handle 429, 503 and lost
connections are in `docs/samples/`.

```bash
curl -s -H "X-API-Key: $ANPR_KEY" -H "Content-Type: image/jpeg" --data-binary @frame.jpg \
  "$ANPR_URL/v1/live?camera_id=gate-1"
```
```python
answer = api("POST", "/v1/live", json={"camera_id": "gate-1", "image_base64": b64})
```
```js
const answer = await api("POST", "/v1/live", { camera_id: "gate-1", image_base64: b64 });
```

```json
{"ok": true, "camera_id": "acme.gate-1", "frame": 57, "analysed": true,
 "image": {"width": 1920, "height": 1080},
 "results": [{"plate": "KA05MN1234", "status": "confirmed", "track_id": 7, "...": "..."}],
 "events": [],
 "timing_ms": {"decode": 6.1, "detect": 35.0, "ocr": 8.2, "total": 51.0}}
```

* `results`: the vehicles in this picture ([Result](#result)), for drawing.
* `events`: vehicles finished since the last answer, each once, as [Event](#event),
  for storing. Each event is in one answer only: after a lost answer, and when `frame`
  is 1 (the camera has just begun), fetch what you missed with
  `GET /v1/events?camera_id=gate-1&after=<highest seq you have>`.
* `analysed: false` with `"skipped": "no_motion"`: nothing moved, `results` repeats the
  last analysis. With `"skipped": "out_of_order"`: the picture is older than the one before.
  One that is more than 10 s older starts the camera anew.
* `warning`: only when `ts_ms` cannot be right (not milliseconds, or more than 10 minutes in
  the future). The time of arrival is used instead.

### GET /v1/live, GET and DELETE /v1/live/{camera_id}, GET /v1/live/{camera_id}/frame.jpg

`GET /v1/live` answers `{"ok": true, "cameras": [LiveCamera]}`, `GET /v1/live/{camera_id}`
`{"ok": true, "camera": LiveCamera}`, and `frame.jpg` is the last picture with boxes.
`DELETE` ends the camera at once and answers `{"ok": true, "events": [Event]}` with
its last events. `404` when no such camera is live.

```bash
curl -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/live"
curl -s -X DELETE -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/live/gate-1"
```

See [LiveCamera](#livecamera) for the members; `advice` says in one sentence when plates
are too small to read well.

## 8. Cameras

These are the cameras the server reads itself by their stream address. What a company
key may give as `url`: `rtsp`, `http` and `https`, all of them over TCP; no
files, devices or listening addresses, never this machine itself (loopback or link-local), and
private networks only when the company has `allow_lan`. The server checks this at every connection,
also for cameras that the operator enters for a company (ids such as `acme.gate-1`), and it does not
follow a camera that sends it on to a forbidden address. Registered and live cameras together
count for `max_cameras`, and at most 100 can be registered. Every picture the server analyses counts for
the company's `images_per_day`; when they are used up, its cameras pause until midnight.

### GET /v1/cameras

Lists all cameras (from the config file and the API) with live status.

```bash
curl -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/cameras"
```
```python
for c in api("GET", "/v1/cameras")["cameras"]:
    print(c["id"], c["running"], c["status"] and c["status"]["state"]["state"])
```
```js
const { cameras } = await api("GET", "/v1/cameras");
```

```json
{"ok": true, "cameras": [{
  "id": "gate1",
  "name": "Main gate entry",
  "url": "rtsp://anpr:***@192.168.1.20:554/Streaming/Channels/101",
  "url_masked": "rtsp://anpr:***@192.168.1.20:554/Streaming/Channels/101",
  "enabled": true,
  "fps": 6.0,
  "width": null,
  "height": null,
  "rtsp_transport": "tcp",
  "hwaccel": null,
  "roi": [0.0, 0.3, 1.0, 1.0],
  "motion": null,
  "require_vehicle": null,
  "min_motion": null,
  "static_zones": null,
  "detect_mode": null,
  "loop_file": false,
  "realtime": true,
  "company": null,
  "running": true,
  "paused": null,
  "status": {"state": {"state": "streaming"}, "fps_in": 11.9, "frames_total": 1203456, "frames_dropped": 0,
             "reconnects": 1, "last_frame_ms": 1798014601123, "last_error": null, "width": 1920, "height": 1080},
  "stats": {"frames": 1203456, "analysed": 220311, "events": 1874, "confirmed": 1602, "unconfirmed": 211,
            "rejected_candidates": 913, "last_event_ms": 1798014590000, "avg_analyse_ms": 92.4},
  "frame_url": "/v1/cameras/gate1/frame.jpg",
  "mjpeg_url": "/v1/cameras/gate1/mjpeg"
}]}
```

* `url` is always masked; the password is never returned.
* `fps`, `motion`, `require_vehicle`, `min_motion`, `static_zones`,
  `detect_mode`: `null` means "use the server default". `detect_mode` is
  `"vehicle_first"` (overview and road cameras) or `"full_frame"` (close-up
  gate cameras); see [POST /v1/detect](#post-v1detect-alias-post-v1detectscene).
* `status.state.state` is `connecting`, `streaming`, `backoff` (with
  `retry_in_ms`), `stopped` or `failed` (with `error`); `last_error` keeps the
  most recent ffmpeg/connection error even after recovery. `status` and
  `stats` are `null` when the camera is not running.
* `paused` is `"daily_limit"` while the camera waits because its company has used up
  its pictures for today, otherwise `null`.
* `frame_url` and `mjpeg_url` are complete addresses when `[server] public_base_url` is set;
  otherwise they begin with `/` and belong behind the address of the server.

### POST /v1/cameras

Creates a camera and starts it (unless `"enabled": false`). Fields are the
camera keys from `deploy/anpr.example.toml`; only `id` and `url` are required.
Returns `201` with the camera, `409` if the id exists, `422` if invalid (id
format, empty URL, `roi` not normalised, `fps` outside 0.2-30).

```bash
curl -s -X POST -H "X-API-Key: $ANPR_KEY" -H "Content-Type: application/json" "$ANPR_URL/v1/cameras" \
  -d '{"id":"gate1","name":"Main gate entry","url":"rtsp://anpr:S3cret@192.168.1.20:554/Streaming/Channels/101","fps":6,"roi":[0,0.3,1,1]}'
```
```python
cam = api("POST", "/v1/cameras", json={
    "id": "gate1", "name": "Main gate entry",
    "url": "rtsp://anpr:S3cret@192.168.1.20:554/Streaming/Channels/101",
    "fps": 6, "roi": [0, 0.3, 1, 1],
})["camera"]
```
```js
const { camera } = await api("POST", "/v1/cameras", {
  id: "gate1", name: "Main gate entry",
  url: "rtsp://anpr:S3cret@192.168.1.20:554/Streaming/Channels/101",
  fps: 6, roi: [0, 0.3, 1, 1],
});
```

Cameras created through the API are stored in the database. A camera with the
same id in `anpr.toml` is overwritten by the file at the next service start.

### GET /v1/cameras/{id}

One camera, same object as in the list (`{"ok": true, "camera": {...}}`).

```bash
curl -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/cameras/gate1"
```
```python
cam = api("GET", "/v1/cameras/gate1")["camera"]
```
```js
const { camera } = await api("GET", "/v1/cameras/gate1");
```

### PATCH /v1/cameras/{id}

Changes some settings. Top-level keys in the body replace the stored values
(`id` cannot change; nested objects such as `motion` are replaced as a whole;
unknown keys are ignored). A `url` that still contains the mask `***` (for
example echoed back by a UI) is ignored, so the stored password is kept. The
camera restarts with the new settings, or stops if `enabled` becomes false.
Returns `{"ok": true, "camera": {...}}`, or `422` (`invalid`) for values the
camera does not accept.

`null` removes a per-camera setting so that the server default applies again
(for `roi`: the whole frame, for `width`/`height`: the stream's own size,
for `hwaccel`: software decoding). This works for the optional keys `fps`,
`width`, `height`, `hwaccel`, `roi`, `motion`, `require_vehicle`,
`min_motion`, `static_zones` and `detect_mode`. The other keys (`name`, `url`, `enabled`,
`rtsp_transport`, `loop_file`, `realtime`) always hold a value: `null` for
one of them is rejected with `422`; send the value instead (defaults:
`"name": ""`, `"enabled": true`, `"rtsp_transport": "tcp"`,
`"loop_file": false`, `"realtime": true`).

```bash
curl -s -X PATCH -H "X-API-Key: $ANPR_KEY" -H "Content-Type: application/json" \
  -d '{"fps":4,"roi":[0.1,0.35,0.9,1.0]}' "$ANPR_URL/v1/cameras/gate1"
```
```python
api("PATCH", "/v1/cameras/gate1", json={"fps": 4, "roi": [0.1, 0.35, 0.9, 1.0]})
```
```js
await api("PATCH", "/v1/cameras/gate1", { fps: 4, roi: [0.1, 0.35, 0.9, 1.0] });
```

### DELETE /v1/cameras/{id}

Stops the camera and deletes it (`{"ok": true}`; `404` if unknown). Stored
events and evidence are kept until retention removes them. A camera that is
also defined in `anpr.toml` comes back at the next start: remove it from the
file too.

```bash
curl -s -X DELETE -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/cameras/gate1"
```
```python
api("DELETE", "/v1/cameras/gate1")
```
```js
await api("DELETE", "/v1/cameras/gate1");
```

### POST /v1/cameras/{id}/start and /stop

Starts or stops the live worker and stores `enabled = true/false`, so the
choice survives restarts. Returns `{"ok": true, "camera": {...}}`.

```bash
curl -s -X POST -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/cameras/gate1/stop"
curl -s -X POST -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/cameras/gate1/start"
```
```python
api("POST", "/v1/cameras/gate1/stop"); api("POST", "/v1/cameras/gate1/start")
```
```js
await api("POST", "/v1/cameras/gate1/stop"); await api("POST", "/v1/cameras/gate1/start");
```

### POST /v1/cameras/{id}/snapshot

Analyses the camera's newest frame now (for example when a loop detector or
barrier controller triggers). If the camera is not running, the service
connects once and grabs a frame (up to 15 s; `503 no_frame` when that fails). The optional JSON body takes the
`/v1/detect` options; here `save` defaults to **true** (an event with `source:
"snapshot"` is stored) and `roi` defaults to the camera's ROI. The response
has the `/v1/detect` format.

```bash
curl -s -X POST -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/cameras/gate1/snapshot"
curl -s -X POST -H "X-API-Key: $ANPR_KEY" -H "Content-Type: application/json" \
  -d '{"save":false,"annotate":true}' "$ANPR_URL/v1/cameras/gate1/snapshot"
```
```python
res = api("POST", "/v1/cameras/gate1/snapshot", json={"annotate": True})
plates = [p["plate_text"] for p in res["scene"]["plates"] if p["read_status"] == "read"]
```
```js
const res = await api("POST", "/v1/cameras/gate1/snapshot", { annotate: true });
```

### GET /v1/cameras/{id}/frame.jpg

The latest analysed frame as JPEG, with detection boxes unless
`annotate=0`. `404` if the camera is not running; `503 no_frame` until the first frame
has arrived (`Retry-After` says when to ask again).

```bash
curl -s -H "X-API-Key: $ANPR_KEY" -o gate1.jpg "$ANPR_URL/v1/cameras/gate1/frame.jpg?annotate=0"
```
```python
open("gate1.jpg", "wb").write(api("GET", "/v1/cameras/gate1/frame.jpg", params={"annotate": 0}))
```
```js
const jpeg = await api("GET", "/v1/cameras/gate1/frame.jpg?annotate=0");   // Uint8Array
```

### GET /v1/cameras/{id}/mjpeg

A live MJPEG stream (`multipart/x-mixed-replace; boundary=frame`) of the
analysed frames with boxes. Query: `fps` (0.5-15, default 5), `annotate`
(default 1). Every viewer costs one JPEG encode per frame on the server.

```html
<img src="https://anpr.example.com/v1/cameras/gate1/mjpeg?fps=5&api_key=anpr_..." alt="gate1 live">
```
```bash
curl -s -N -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/cameras/gate1/mjpeg?fps=2" --max-time 5 -o sample.mjpeg
```
```python
# Grab single frames from the MJPEG stream
with session.get(BASE + "/v1/cameras/gate1/mjpeg", params={"fps": 2}, stream=True, timeout=(5, 30)) as r:
    buf = b""
    for chunk in r.iter_content(65536):
        buf += chunk
        start, end = buf.find(b"\xff\xd8"), buf.find(b"\xff\xd9")
        if start != -1 and end > start:
            open("frame.jpg", "wb").write(buf[start:end + 2])
            break
```
```js
// Browsers render MJPEG natively in <img>; set the src as shown above.
document.querySelector("#live").src = `${BASE}/v1/cameras/gate1/mjpeg?fps=5&api_key=${encodeURIComponent(KEY)}`;
```

### GET /v1/cameras/{id}/zones

Informational only: returns a note that learnt static false-positive zones
live in memory per running camera. Not a stable part of the API.

## 9. Events

An **event** is one vehicle passage (live cameras) or one vehicle in an
analysed image (`save=true`). Live events are emitted when the tracker has
seen a vehicle long enough or the vehicle leaves; the plate is **confirmed**
when several reads agree (or one read is extremely confident on a verified
plate on a vehicle). See [Event](#event) for all fields.

### GET /v1/events

Query parameters (all optional):

| Parameter | Meaning |
|---|---|
| `camera_id` | Only this camera |
| `plate` | Exact plate (`KA05MN1234`) or a prefix with a trailing `*` (`KA05*`); case, spaces and punctuation are ignored (`ka-05 mn 1234` finds `KA05MN1234`) |
| `fuzzy` | `true`: OCR-aware match for `plate`: one arbitrary character edit, or up to three confusable characters such as 0/O, 8/B (ignored for prefix searches) |
| `from`, `to` | Time range (epoch ms, epoch s or RFC 3339); `400` when it cannot be read |
| `vehicle_type` | `car`, `motorcycle`, ... (the detector's class names) |
| `color` | Vehicle colour name |
| `valid_only` | `true`: only plates in a valid Indian format |
| `confirmed_only` | `true`: only events with `plate_status == "confirmed"` |
| `after` | Events with `seq` higher than this, **oldest first** (polling, catching up) |
| `before` | Pagination cursor: return events with `seq` lower than this |
| `company` | Admin keys only: events of this company |
| `limit` | Page size, default 50, maximum 500 |

Events are returned newest first, or oldest first with `after`. `next_before` is the cursor for the next
(older) page. A page with fewer than `limit` events is the last one; `next_before` is then `null`.

```bash
curl -s -H "X-API-Key: $ANPR_KEY" \
  "$ANPR_URL/v1/events?camera_id=gate1&from=2026-12-22T00:00:00Z&confirmed_only=true&limit=100"
curl -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/events?plate=KA05*&fuzzy=true"
```
```python
def all_events(**filters):
    """Yield every matching event, following the pagination cursor."""
    params = dict(filters, limit=500)
    while True:
        page = api("GET", "/v1/events", params=params)
        yield from page["events"]
        if page["next_before"] is None:
            return
        params["before"] = page["next_before"]

for ev in all_events(camera_id="gate1", **{"from": "2026-12-22T00:00:00Z"}, confirmed_only="true"):
    print(ev["ts"], ev["plate_text"], ev["vehicle_type"])
```
```js
async function* allEvents(filters = {}) {
  const params = new URLSearchParams({ ...filters, limit: "500" });
  for (;;) {
    const page = await api("GET", `/v1/events?${params}`);
    yield* page.events;
    if (page.next_before === null) return;
    params.set("before", String(page.next_before));
  }
}
for await (const ev of allEvents({ camera_id: "gate1", confirmed_only: "true" })) console.log(ev.plate_text);
```

Response: `{"ok": true, "events": [Event, ...], "next_before": 1041}`.

**Pictures:** `full_image` shows the whole vehicle when it was ever fully in view
(`extra.whole_vehicle`). `plate_image` is where the plate was read best, which can be another
picture; `plate_bbox` is `null` when the plate is not visible in `full_image`.

**Vehicles still in view:** a camera's vehicle is listed as soon as its plate is confirmed, with
`extra.in_view: true`; one without a confirmed plate is listed when it is finished. What is known about it can still change, and it can be taken back when
it turns out to be a vehicle already listed. When it is finished the event keeps its `id`,
gets a new, higher `seq`, and `in_view` is gone. Polling with `after`, the live stream and
webhooks give finished vehicles only, each one once.

**Polling:** with `after` the response is `{"ok": true, "events": [...], "next_after": 1234}`.
Store the events, save `next_after` and ask again with it: at once while events come,
otherwise after a second or two. Start with `after=0` for everything that is stored, or with the
`seq` of the newest event (`GET /v1/events?limit=1`) for everything from now on. An `after` higher than any number the
server has given out (somebody started it with a new database) counts as 0: you get everything, and the event `id`
tells you what you have already.

```bash
curl -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/events?after=1042&limit=500"
```
```python
def new_events(after):
    """Yield (event, number to save) for everything stored after that number."""
    while True:
        page = api("GET", "/v1/events", params={"after": after, "limit": 500})
        for ev in page["events"]:
            yield ev, ev["seq"]
        after = page["next_after"]
        if not page["events"]:
            time.sleep(2)
```

### GET /v1/events/{id}

One event: `{"ok": true, "event": Event}`; `404` if unknown (or deleted by
retention).

```bash
curl -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/events/evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c"
```
```python
ev = api("GET", "/v1/events/evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c")["event"]
```
```js
const { event } = await api("GET", "/v1/events/evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c");
```

### GET /v1/stats

Aggregates for a time range (`from`, `to`; default the last 24 hours; admin
keys may add `company=<id>`):
`{"ok": true, "from_ms": ..., "to_ms": ..., "stats": {...}}`.

```bash
curl -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/stats?from=2026-12-21T00:00:00Z&to=2026-12-22T00:00:00Z"
```
```python
stats = api("GET", "/v1/stats", params={"from": "2026-12-21T00:00:00Z"})["stats"]
```
```js
const { stats } = await api("GET", "/v1/stats?from=2026-12-21T00:00:00Z");
```

```json
{"ok": true, "from_ms": 1797811200000, "to_ms": 1797897600000,
 "stats": {
   "from_ms": 1797811200000, "to_ms": 1797897600000,
   "totals": {"events": 1250, "plates_read": 1102, "valid_plates": 1080, "no_plate": 148,
              "alerts": 3, "unique_plates": 640, "cameras": 2},
   "by_type": {"car": 900, "motorcycle": 260, "truck": 90},
   "by_camera": {"gate1": 700, "gate2": 550},
   "by_color": {"white": 410, "black": 220, "...": 0},
   "by_status": {"confirmed": 1040, "unconfirmed": 62, "none": 148},
   "by_hour": [{"ts_ms": 1797811200000, "count": 12, "plates": 11}, "..."],
   "top_plates": [{"plate": "KA05MN1234", "count": 9}, "..."],
   "read_rate": 0.8816}}
```

`by_hour` holds UTC hour buckets (start time in `ts_ms`), zero-filled when
the range spans at most 93 days. `read_rate` is `plates_read / events`.

## 10. Live events (SSE)

`GET /v1/events/stream` keeps an HTTP response open and pushes events as
[Server-Sent Events](https://html.spec.whatwg.org/multipage/server-sent-events.html):

```text
event: plate
data: {"id":"evt_3f2a...","camera_id":"gate1","plate_text":"KA05MN1234","plate_status":"confirmed",...}

: ping
```

| `event:` | `data:` | When |
|---|---|---|
| `plate` | [Event](#event) | A plate was **confirmed** on a live camera |
| `alert` | [Event](#event) with non-empty `watchlist_hits` | A confirmed plate matched the watchlist (any list); sent **in addition** to `plate` |
| `vehicle` | [Event](#event) | A vehicle event without a confirmed plate (`plate_status` `unconfirmed` or `none`) |
| `camera` | `{"camera_id": "gate1", "status": CameraStatus}` | A camera changed state (`connecting`, `streaming`, `backoff`, ...) |
| `lagged` | `{"skipped": 12}` | This client was too slow and missed `skipped` messages |

Query parameters: `camera_id` (only this camera's events) and
`unconfirmed=false` (drop `vehicle` events). A comment line `: ping` is sent
every 15 seconds; treat 45-60 seconds without any data as a dead connection
and reconnect.

The stream has **no replay**: events that happen while a client is
disconnected are not resent (there are no SSE `id:` fields, so
`Last-Event-ID` has no effect). Catch up from the database with the event
`seq` instead: every stored event gets the next higher `seq`, and numbers are
never reused.

1. Keep the highest `seq` you have received (`last_seq`).
2. After a reconnect or a `lagged` message, first open the stream again (from
   then on new events queue up on the connection), then page through
   `GET /v1/events` (newest first, without `confirmed_only`) until you reach
   events with `seq <= last_seq - 200`.
3. Of those, keep the events with `plate_status == "confirmed"` (exactly the
   ones the stream sends as `plate`), drop ids you have already handled and
   handle the rest oldest first.

The margin of 200 covers events that two cameras store at almost the same
moment and send in the opposite order. Do not catch up with
`from=<ts_ms>`: `ts_ms` is the time of the evidence frame, which can be
seconds to minutes older than the moment the event was stored and sent, so a
missed event can be older than the last one you received. Without SSE, polling
`GET /v1/events?after=` (section 9) does the same with less code. For guaranteed
delivery to another system use webhooks (section 12).

Reverse proxies must not buffer this response: the configurations in
`deploy/caddy` and `deploy/nginx` handle that.

**curl:**

```bash
curl -N -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/events/stream?unconfirmed=false"
```

**Python** (requests; reconnects and catches up, handles every confirmed
plate exactly once while it runs):

```python
import json
import time
from collections import OrderedDict

import requests

OVERLAP = 200   # sequence numbers re-checked on catch-up (see above)


class Seen:
    """Ids of recently handled events; forgets the oldest beyond `size`."""

    def __init__(self, size=10_000):
        self.ids, self.size = OrderedDict(), size

    def add(self, event_id):
        """Remember event_id; True if it was not handled before."""
        if event_id in self.ids:
            return False
        self.ids[event_id] = True
        if len(self.ids) > self.size:
            self.ids.popitem(last=False)
        return True


def handle(ev):
    """Called once per confirmed plate, live or caught up."""
    print(ev["ts"], ev["camera_id"], ev["plate_text"])
    if ev["watchlist_hits"]:                     # the same event as the SSE `alert`
        print("WATCHLIST", ev["plate_text"], [h["list"] for h in ev["watchlist_hits"]])


def catch_up(since, seen, newest):
    """Handle stored confirmed events with seq > since, oldest first.
    Returns the highest seq seen (at least `newest`)."""
    missed, params = [], {"limit": 500}
    while True:
        page = api("GET", "/v1/events", params=params)
        events = page["events"]                  # newest first
        missed += [ev for ev in events if ev["seq"] > since]
        if page["next_before"] is None or events[-1]["seq"] <= since:
            break
        params["before"] = page["next_before"]
    for ev in reversed(missed):
        newest = max(newest, ev["seq"])
        if ev["plate_status"] == "confirmed" and seen.add(ev["id"]):
            handle(ev)
    return newest


def sse_messages(response):
    """Yield (event, data) from an open SSE response."""
    event, data = "message", []
    for line in response.iter_lines(decode_unicode=True):
        if line == "":                           # blank line = end of one message
            if data:
                yield event, json.loads("\n".join(data))
            event, data = "message", []
        elif line.startswith(":"):               # keep-alive comment
            continue
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())


def follow(start_seq=None):
    """Handle confirmed plates stored after start_seq (default: from now on)."""
    if start_seq is None:
        newest = api("GET", "/v1/events", params={"limit": 1})["events"]
        start_seq = newest[0]["seq"] if newest else 0
    seen, last_seq = Seen(), start_seq
    while True:
        try:
            with session.get(BASE + "/v1/events/stream", params={"unconfirmed": "false"},
                             headers={"Accept": "text/event-stream"}, stream=True,
                             timeout=(5, 60)) as r:          # 60 s without data = dead
                r.raise_for_status()             # subscribed: new events queue up from here
                last_seq = catch_up(max(start_seq, last_seq - OVERLAP), seen, last_seq)
                for kind, data in sse_messages(r):
                    if kind == "plate":
                        last_seq = max(last_seq, data["seq"])
                        if seen.add(data["id"]):
                            handle(data)
                    elif kind == "lagged":       # messages were dropped:
                        break                    # reconnect and catch up
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            print("stream interrupted:", exc)
        time.sleep(2)


if __name__ == "__main__":
    follow()
```

To continue where a previous run of your program stopped, store `last_seq`
and call `follow(start_seq=saved - OVERLAP)`; events near that point may then
be handled a second time, so make `handle` idempotent (key on the event `id`).

**Browser** (`EventSource` cannot send headers, so the key goes in the URL;
the browser reconnects automatically):

```js
const url = `${BASE}/v1/events/stream?unconfirmed=false&api_key=${encodeURIComponent(KEY)}`;
const es = new EventSource(url);
es.addEventListener("plate", (e) => {
  const ev = JSON.parse(e.data);
  console.log(ev.ts, ev.camera_id, ev.plate_text, ev.full_image_url);
});
es.addEventListener("alert", (e) => console.warn("watchlist", JSON.parse(e.data).watchlist_hits));
es.addEventListener("camera", (e) => console.log("camera", JSON.parse(e.data)));
es.onerror = () => console.log("SSE connection lost, the browser retries");
// After a reconnect (es.onopen), fetch missed events by seq as in the Python example.
```

Evidence URLs in events need the key too; in a browser append
`?api_key=...` to them for `<img>` tags.

**Node.js 18+** (fetch stream, no extra packages):

```js
async function* sse(path, signal) {
  const res = await fetch(BASE + path, { headers: { "X-API-Key": KEY, Accept: "text/event-stream" }, signal });
  if (!res.ok) throw new Error(`SSE HTTP ${res.status}`);
  const decoder = new TextDecoder();
  let buf = "";
  for await (const chunk of res.body) {
    buf += decoder.decode(chunk, { stream: true }).replace(/\r\n/g, "\n");
    let end;
    while ((end = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, end);
      buf = buf.slice(end + 2);
      let event = "message";
      const data = [];
      for (const line of block.split("\n")) {
        if (line.startsWith(":")) continue;                     // keep-alive
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
      }
      if (data.length) yield { event, data: JSON.parse(data.join("\n")) };
    }
  }
}

for (;;) {
  const watchdog = new AbortController();
  let timer = setTimeout(() => watchdog.abort(), 60_000);
  try {
    for await (const { event, data } of sse("/v1/events/stream?unconfirmed=false", watchdog.signal)) {
      clearTimeout(timer); timer = setTimeout(() => watchdog.abort(), 60_000);
      if (event === "plate") console.log(data.ts, data.camera_id, data.plate_text);
    }
  } catch (err) {
    console.error("stream interrupted:", err.message);
  } finally {
    clearTimeout(timer);
  }
  await new Promise((r) => setTimeout(r, 2000));   // then reconnect and catch up by seq (Python example)
}
```

Note: the keep-alive comments do not pass through the generator above, so the
watchdog only sees real events. Use a 60 s watchdog only on busy sites, or
reset it on every received chunk instead.

## 11. Watchlist

Plates to watch for. Every stored event with a plate read is checked against
the watchlist and carries the matches in `watchlist_hits`. When the plate is
**confirmed** on a live camera and matches, an `alert` is sent (SSE and
webhooks) in addition to the normal `plate` event; unconfirmed reads never
raise alerts. The `list` name is free text (trimmed and stored in lower case;
empty means `blacklist`): use it to tell lists apart (`blacklist`,
`whitelist`, `vip`, ...) and decide in your integration what a hit means; an
alert is raised for every list, including `whitelist`. Expired entries never
match but are still listed by `GET /v1/watchlist`.

Each company has its own list, which applies to its cameras only; its entries
carry `"owner": "<company id>"`. The list of the admin applies to cameras
without a company.

### GET /v1/watchlist

```bash
curl -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/watchlist"
```
```python
entries = api("GET", "/v1/watchlist")["entries"]
```
```js
const { entries } = await api("GET", "/v1/watchlist");
```

```json
{"ok": true, "entries": [{"id": 7, "plate": "KA05MN1234", "list": "blacklist", "label": "Stolen vehicle",
  "notes": "FIR 123/2026", "fuzzy": true, "created_ms": 1797900000000, "expires_ms": 1800000000000}]}
```

### POST /v1/watchlist

| Field | Type | Default | Meaning |
|---|---|---|---|
| `plate` | string | required | Normalised to letters and digits; 4-14 characters after normalising |
| `list` | string | `"blacklist"` | List name |
| `label`, `notes` | string | none | Free text shown to operators |
| `fuzzy` | bool | `true` | Also match near reads: one arbitrary character edit, or up to three OCR-confusable characters (0/O, 1/I, 8/B, ...) |
| `expires_at` | epoch ms, epoch s or RFC 3339 | never | The entry stops matching after this time |

Returns `201 {"ok": true, "entry": {...}}`; `422` if the plate is too short or
long, or if `expires_at` cannot be read. Adding a plate that is already on the same list updates that entry
(label, notes, fuzzy, expiry) and keeps its `id`, so repeating a request never
creates duplicates.

```bash
curl -s -X POST -H "X-API-Key: $ANPR_KEY" -H "Content-Type: application/json" "$ANPR_URL/v1/watchlist" \
  -d '{"plate":"KA 05 MN 1234","list":"blacklist","label":"Stolen vehicle","expires_at":"2027-01-31T23:59:59Z"}'
```
```python
entry = api("POST", "/v1/watchlist", json={"plate": "KA05MN1234", "list": "whitelist", "label": "Director"})["entry"]
```
```js
const { entry } = await api("POST", "/v1/watchlist", { plate: "KA05MN1234", list: "whitelist", label: "Director" });
```

### DELETE /v1/watchlist/{id}

```bash
curl -s -X DELETE -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/watchlist/7"
```
```python
api("DELETE", "/v1/watchlist/7")
```
```js
await api("DELETE", "/v1/watchlist/7");
```

Returns `{"ok": true}`, or `404` if the entry does not exist.

## 12. Webhooks

Webhooks push events to your system with retries; they are the recommended
integration for ERP, access control and alerting. They are added with
[`POST /v1/webhooks`](#post-v1webhooks) or in the dashboard (effective at once), or in
`anpr.toml` (`[[webhooks]]`, see `deploy/anpr.example.toml`; loaded at start-up).
A webhook of a company gets only events of its own cameras.

### Delivery

| Kind (`X-ANPR-Event`) | Body | Sent when |
|---|---|---|
| `plate` | [Event](#event) | A plate is confirmed on a camera (section 8) or in `/v1/live` |
| `alert` | [Event](#event) with `watchlist_hits` | A confirmed plate matches the watchlist (in addition to `plate`) |
| `test` | `{"test": true, "message": "ANPR webhook test", "ts_ms": 1798014601123}` | `POST /v1/webhooks/test`, `POST /v1/webhooks/{id}/test` |

Camera state changes are published on the SSE stream only.

Each delivery is an HTTP `POST` of the JSON body above with
`Content-Type: application/json`, `User-Agent: anpr-webhook/<version>` and
these headers:

| Header | Value |
|---|---|
| `X-ANPR-Event` | `plate`, `alert` or `test` |
| `X-ANPR-Delivery` | Delivery id (`dlv_` + 32 hex characters); identical on every retry of the same delivery |
| `X-ANPR-Timestamp` | Unix epoch milliseconds of **this attempt** (every retry is signed again) |
| `X-ANPR-Signature` | `sha256=` + lowercase hex(HMAC-SHA256(secret, `<X-ANPR-Timestamp>` + `.` + raw body)). Always sent. An endpoint without a `secret` is signed with the empty string, which proves nothing (the server logs a warning): give every endpoint a secret |
| `X-ANPR-Attempt` | Attempt number, starting at 1 |

Behaviour:

* Deliveries are written to a queue in the database before they are sent,
  so they survive restarts and network outages.
* Any `2xx` response completes the delivery. Anything else, including
  redirects (they are not followed), connection errors and timeouts
  (`timeout_ms`, default 5000 per attempt), is retried after 2, 4, 8, ...
  seconds (doubling, capped at 1 hour) until `max_attempts` (default 10);
  then the delivery is marked `dead` and kept in the queue table. With the
  defaults a failing receiver is retried for about 17 minutes. Counters are
  in `GET /v1/webhooks` and `GET /v1/health`.
* Delivery is **at least once**: the same event can arrive twice (for example
  when your 2xx response was lost). De-duplicate on `X-ANPR-Delivery`, or on the
  event `id` together with `X-ANPR-Event` (`plate` and `alert` of one vehicle have the same `id`).
* Up to 4 deliveries per endpoint are in flight at once, so order is not
  guaranteed; use `ts_ms` / `seq` to order events.
* Filters: an endpoint receives a kind when `events` is empty, contains
  `"*"` or lists the kind, and a camera when `cameras` is empty, contains
  `"*"` or lists the camera id. `test` deliveries ignore both filters.
* For webhooks from `anpr.toml`, deliveries are bound to the URL. If you change or remove one, deliveries still queued for the old URL are marked `dead` at
  the next start (a warning is logged). The secret is read at send time:
  after a secret change, queued deliveries are signed with the new secret.
* Payloads above 4 MiB are dropped and counted in `dropped` (events are far
  smaller; evidence images are sent as URLs, never inline).

Receiver rules: verify the signature on the **raw body bytes** before parsing
JSON; reject timestamps more than 5 minutes away from your clock (replay
protection; keep the receiver's clock synchronised with NTP); answer `2xx`
within the timeout and do slow work (database writes, barrier commands)
asynchronously; make processing idempotent. To rotate a secret without
losing deliveries, let the receiver accept the old and the new secret, change
the secret on the server (`POST /v1/webhooks` with the same `url` and the new
`secret`, or `anpr.toml` and a restart), then remove the old secret from the receiver.

### Verifying signatures: Python

Framework-independent check, then a Flask receiver:

```python
import hashlib
import hmac
import json
import time

SECRET = b"replace-with-the-webhook-secret"      # the secret of the webhook, as bytes
MAX_AGE_MS = 5 * 60 * 1000                        # replay window


def verify_anpr_signature(secret: bytes, timestamp: str, signature: str, body: bytes,
                          max_age_ms: int = MAX_AGE_MS) -> bool:
    if not timestamp.isdigit() or not signature.startswith("sha256="):
        return False
    if abs(time.time() * 1000 - int(timestamp)) > max_age_ms:
        return False
    expected = hmac.new(secret, timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature[len("sha256="):])


# Flask (pip install flask)
from flask import Flask, abort, request

app = Flask(__name__)
seen_deliveries = set()                          # use your database in production


@app.post("/hooks/anpr")
def anpr_webhook():
    body = request.get_data(cache=False)         # raw bytes, exactly as sent
    if not verify_anpr_signature(SECRET, request.headers.get("X-ANPR-Timestamp", ""),
                                 request.headers.get("X-ANPR-Signature", ""), body):
        abort(401)
    delivery = request.headers.get("X-ANPR-Delivery", "")
    if delivery in seen_deliveries:
        return "", 204                           # duplicate: acknowledge again
    seen_deliveries.add(delivery)
    kind = request.headers.get("X-ANPR-Event")
    event = json.loads(body)
    if kind == "alert":
        lists = {h["list"] for h in event["watchlist_hits"]}
        print("ALERT", event["plate_text"], lists, event["full_image_url"])
    elif kind == "plate":
        print("plate", event["camera_id"], event["plate_text"], event["ts"])
    return "", 204
```

### Verifying signatures: Node.js

Express must give you the raw body (`express.raw`), not parsed JSON:

```js
import crypto from "node:crypto";
import express from "express";                          // npm install express

const SECRET = process.env.ANPR_WEBHOOK_SECRET;          // the secret of the webhook
const MAX_AGE_MS = 5 * 60 * 1000;                        // replay window

export function verifyAnprSignature(secret, timestamp, signature, rawBody, maxAgeMs = MAX_AGE_MS) {
  if (!/^\d+$/.test(timestamp ?? "") || !(signature ?? "").startsWith("sha256=")) return false;
  if (Math.abs(Date.now() - Number(timestamp)) > maxAgeMs) return false;
  const expected = crypto.createHmac("sha256", secret).update(`${timestamp}.`).update(rawBody).digest("hex");
  const a = Buffer.from(signature.slice("sha256=".length), "utf8");
  const b = Buffer.from(expected, "utf8");
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

const app = express();
const seen = new Set();                                  // use your database in production

app.post("/hooks/anpr", express.raw({ type: "application/json", limit: "1mb" }), (req, res) => {
  if (!verifyAnprSignature(SECRET, req.get("X-ANPR-Timestamp"), req.get("X-ANPR-Signature"), req.body)) {
    return res.sendStatus(401);
  }
  const delivery = req.get("X-ANPR-Delivery");
  if (seen.has(delivery)) return res.sendStatus(204);    // duplicate
  seen.add(delivery);
  const kind = req.get("X-ANPR-Event");
  const event = JSON.parse(req.body.toString("utf8"));
  res.sendStatus(204);                                   // acknowledge fast, then work
  if (kind === "alert") console.warn("ALERT", event.plate_text, event.watchlist_hits.map((h) => h.list));
  else if (kind === "plate") console.log("plate", event.camera_id, event.plate_text, event.ts);
});

app.listen(3000);
```

### GET /v1/webhooks

The caller's webhooks and how their deliveries go; an admin sees those of
everybody and the total counters in `deliveries` (not present for companies). Secrets
are never shown.

```bash
curl -s -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/webhooks"
```
```python
for h in api("GET", "/v1/webhooks")["endpoints"]:
    print(h["url"], h["delivered"], h["dead"], h["last_error"])
```
```js
const { endpoints } = await api("GET", "/v1/webhooks");
```

```json
{"ok": true,
 "endpoints": [{"id": "wh_7c1e", "source": "api", "company": "acme", "url": "https://vms.example.com/hooks/anpr",
                "events": ["plate", "alert"], "cameras": [], "signed": true, "timeout_ms": 5000, "max_attempts": 10,
                "delivered": 152, "failed_attempts": 1, "dead": 0, "consecutive_failures": 0,
                "last_success_ms": 1798014601900, "last_failure_ms": 1798010000000, "last_error": null}],
 "deliveries": {"endpoints": 1, "pending": 0, "delivered": 152, "dead": 0,
                "enqueued": 12, "attempts": 13, "failed_attempts": 1, "dropped": 0}}
```

`source` is `api`, or `config` for webhooks from `anpr.toml` (these have an empty `id` and can only
be changed there). `company` is `null` for webhooks of the operator. `deliveries` has the
same fields as `webhooks` in [`/v1/health`](#get-v1health-public). A growing `dead` or
`consecutive_failures` means a receiver is failing; `last_error` says why.

### POST /v1/webhooks

| Field | Type | Default | Meaning |
|---|---|---|---|
| `url` | string | required | `http(s)://` address that receives the events. For companies never this machine itself, and private networks only with `allow_lan` |
| `secret` | string | made by the server | Key for the signature |
| `events` | array | all | `plate`, `alert` |
| `cameras` | array | all of the caller | Camera ids |

Returns `201 {"ok": true, "endpoint": {...}, "secret": "..."}`. **The secret is shown only here.** A
webhook with the same `url` is updated instead (`200`) and keeps its `id`.

```bash
curl -s -X POST -H "X-API-Key: $ANPR_KEY" -H "Content-Type: application/json" "$ANPR_URL/v1/webhooks" \
  -d '{"url":"https://vms.example.com/hooks/anpr","events":["plate","alert"]}'
```
```python
hook = api("POST", "/v1/webhooks", json={"url": "https://vms.example.com/hooks/anpr"})
save_secret(hook["endpoint"]["id"], hook["secret"])       # your function
```
```js
const { endpoint, secret } = await api("POST", "/v1/webhooks", { url: "https://vms.example.com/hooks/anpr" });
```

### DELETE /v1/webhooks/{id}

Removes a webhook added through the API or the dashboard. `404` if it does not exist.

```bash
curl -s -X DELETE -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/webhooks/wh_7c1e"
```

### POST /v1/webhooks/{id}/test and POST /v1/webhooks/test

Sends a `test` message to one webhook, or to all of the caller's. Check the result on the
receiver, or in `GET /v1/webhooks` after a few seconds.

```bash
curl -s -X POST -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/webhooks/wh_7c1e/test"
curl -s -X POST -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/webhooks/test"
```

## 13. Evidence images

Events reference JPEG evidence: `full_image_url` (whole frame),
`annotated_image_url` (with boxes), `plate_image_url` (plate crop) and
`vehicle_image_url` (vehicle crop); any of them can be `null` (disabled in the
config, or the event had no plate/vehicle box). They point to
`/media/<camera>/<YYYYMMDD>/<HHMMSSmmm>_<event id>_<kind>.jpg` and are
absolute URLs when `[server] public_base_url` is set (relative `/media/...`
otherwise: prefix them with your base URL).

Media needs the API key (header, or `?api_key=` for `<img>`) unless
`[auth] media_public = true`. Responses are cacheable privately for one day.
A company gets only pictures of its own cameras. Files are deleted by retention
(`[storage] retention_days`, `max_evidence_gb`, changeable in the dashboard), so copy evidence you must keep into your own system.

```bash
curl -s -H "X-API-Key: $ANPR_KEY" -o plate.jpg "$ANPR_URL/media/gate1/20261223/083001123_evt_3f2a..._plate.jpg"
```
```python
ev = api("GET", "/v1/events", params={"limit": 1})["events"][0]
url = ev["plate_image_url"]
if url:
    jpeg = api("GET", url if url.startswith("/") else url.removeprefix(BASE))   # Python 3.9+
```
```js
const [ev] = (await api("GET", "/v1/events?limit=1")).events;
if (ev.plate_image_url) {
  const path = ev.plate_image_url.startsWith("/") ? ev.plate_image_url : new URL(ev.plate_image_url).pathname;
  const jpeg = await api("GET", path);
}
```

## 14. Object reference

### Result

One vehicle in one picture, in `results` of `/v1/detect` and `/v1/live`.

| Field | Type | Meaning |
|---|---|---|
| `plate` | string or null | Plate, normalised |
| `status` | string | `/v1/detect`: `read` (use it), `uncertain` (`plate` is a guess), `unreadable`, `none` (no plate seen). `/v1/live`: `confirmed` (several pictures agree, use it), `reading`, `none` |
| `confidence` | number or null | 0-1 |
| `state`, `state_name` | string or null | `KA`, `Karnataka` |
| `plate_box`, `vehicle_box` | `[x1,y1,x2,y2]` or null | Pixels of the sent picture |
| `vehicle`, `vehicle_confidence` | string, number | Vehicle class |
| `color` | string or null | Dominant colour |
| `track_id` | integer | Only in `/v1/live`: the same number is the same vehicle in the next pictures |

### LiveCamera

| Field | Type | Meaning |
|---|---|---|
| `camera_id`, `company` | string, string or null | |
| `frames`, `analysed`, `events` | integer | Pictures received, pictures analysed, events so far |
| `fps` | number | Pictures per second |
| `width`, `height` | integer | Picture size |
| `first_ms`, `last_ms` | integer | First and last picture |
| `avg_ms` | number | Average time for one picture |
| `vehicles_now` | integer | Vehicles in view |
| `plate_width_px` | number or null | Usual plate width; 100 and more is good |
| `advice` | string or null | One sentence when plates are too small to read well |

### Event

Returned by `/v1/events`, sent on SSE (`plate`, `alert`, `vehicle`) and in
webhooks.

| Field | Type | Meaning |
|---|---|---|
| `id` | string | `evt_<32 hex>` |
| `seq` | integer | Sequence number, assigned when the event is stored (higher = stored later, never reused); pagination cursor and catch-up point after an SSE reconnect (section 10) |
| `camera_id` | string | Camera id, with the company in front (`acme.gate-1`) for company keys; for `/v1/detect` the given `camera_id` (default `api`) |
| `source` | string | `live`, `api` (`/v1/detect` with `save`) or `snapshot` |
| `ts_ms`, `ts` | integer, string | Event time: the evidence frame (live) or the request time |
| `plate_text` | string or null | Plate, normalised; `null` when no plate was read |
| `plate_raw` | string or null | Raw OCR text of the best read |
| `plate_conf` | number or null | Live: agreement score of the reads (0-1). API: OCR confidence |
| `plate_valid` | bool | `plate_text` has a valid Indian format |
| `plate_format` | string or null | `standard`, `bharat`, `trade_cert`, `temporary`, `temporary_kl`, `bharat_trade`, `military`, `diplomatic`, `legacy` |
| `state_code` | string or null | `KA`, `MH`, ... (`BH` for Bharat series) |
| `vehicle_type` | string | Detector class (`car`, `motorcycle`, ...) or `unknown` |
| `vehicle_type_conf` | number or null | |
| `vehicle_color`, `vehicle_color_conf` | string or null, number or null | Dominant colour name and its share/probability |
| `direction` | string or null | Live: `approaching`, `receding`, `left_to_right`, `right_to_left`, `stationary`, `unknown` |
| `votes`, `reads` | integer | Reads that agreed with `plate_text` / reads considered |
| `vehicle_bbox`, `plate_bbox` | `[x1,y1,x2,y2]` or null | Pixels in the evidence frame |
| `image_w`, `image_h` | integer | Evidence frame size |
| `full_image`, `annotated_image`, `plate_image`, `vehicle_image` | string or null | Evidence paths relative to the evidence folder |
| `full_image_url`, `annotated_image_url`, `plate_image_url`, `vehicle_image_url` | string or null | URLs of the same files (section 13) |
| `watchlist_hits` | array | `[{"entry_id", "list", "plate", "label", "distance"}]`; `distance` 0 = exact |
| `plate_status` | string | Live: `confirmed`, `unconfirmed` (plate seen, reads did not confirm), `none` (no plate). API: `single_image_read`, `unconfirmed`, `none` |
| `extra` | object | `track_id`: the number of this vehicle and its plate on this camera, as drawn on the pictures (`#381`). It goes on after a restart and is never used twice; `camera_id` + `track_id` is unique, and so is `id`. The rest is diagnostics (may change): `accepted_reads`, `verifier`, `linked_vehicle`, `plate_moved`, `track_id`, `first_seen_ms`, `last_seen_ms`, `emit_reason` (`confident`, `track_ended`, `max_age`, `flush`), `state_name`, `plate_reads` (`[[text, confidence], ...]`) |

Example (live, confirmed):

```json
{
  "id": "evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c",
  "seq": 1042,
  "camera_id": "gate1",
  "source": "live",
  "ts_ms": 1798014601123,
  "ts": "2026-12-23T08:30:01.123Z",
  "plate_text": "KA05MN1234",
  "plate_raw": "KA05MN1234",
  "plate_conf": 0.94,
  "plate_valid": true,
  "plate_format": "standard",
  "state_code": "KA",
  "vehicle_type": "car",
  "vehicle_type_conf": 0.91,
  "vehicle_color": "white",
  "vehicle_color_conf": 0.58,
  "direction": "approaching",
  "votes": 3,
  "reads": 4,
  "vehicle_bbox": [412.0, 220.0, 1240.0, 890.0],
  "plate_bbox": [702.0, 690.0, 902.0, 742.0],
  "image_w": 1920,
  "image_h": 1080,
  "full_image": "gate1/20261223/083001123_evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c_full.jpg",
  "annotated_image": "gate1/20261223/083001123_evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c_annotated.jpg",
  "plate_image": "gate1/20261223/083001123_evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c_plate.jpg",
  "vehicle_image": "gate1/20261223/083001123_evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c_vehicle.jpg",
  "watchlist_hits": [],
  "extra": {"plate_status": "confirmed", "accepted_reads": 3, "verifier": 0.97, "linked_vehicle": true,
            "plate_moved": true, "track_id": 381, "first_seen_ms": 1798014599800, "last_seen_ms": 1798014602400,
            "emit_reason": "confident", "state_name": "Karnataka",
            "plate_reads": [["KA05MN1234", 0.96], ["KA05MN1234", 0.93], ["KA05MN1Z34", 0.61], ["KA05MN1234", 0.95]]},
  "full_image_url": "https://anpr.example.com/media/gate1/20261223/083001123_evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c_full.jpg",
  "annotated_image_url": "https://anpr.example.com/media/gate1/20261223/083001123_evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c_annotated.jpg",
  "plate_image_url": "https://anpr.example.com/media/gate1/20261223/083001123_evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c_plate.jpg",
  "vehicle_image_url": "https://anpr.example.com/media/gate1/20261223/083001123_evt_3f2a9c0d4b5e4f6a8b7c9d0e1f2a3b4c_vehicle.jpg",
  "plate_status": "confirmed"
}
```

Which events to act on: for access control and alerts use
`plate_status == "confirmed"` (these are the ones sent as `plate`/`alert`).
`unconfirmed` events are useful for audit and manual review, not for
automatic decisions.

### Scene

Returned by `/v1/detect` and snapshots (schema version 1, compatible with the
earlier Python service). Top level: `schema_version`, `timestamp` (RFC 3339),
`ts` (epoch seconds, fractional), `source`, `image {width, height}`, `counts
{vehicles, plates, plates_read, plates_rejected}`, `vehicles[]`, `plates[]`,
`timings_ms {decode_ms, detect_ms, vehicle_ms, plate_ms, verify_ms, ocr_ms,
color_ms, total_ms}`, `notes[]`. In `vehicle_first` mode `detect_ms` =
`vehicle_ms` (stage 1: vehicles) + `plate_ms` (stage 2: plates inside the
vehicles); in `full_frame` mode both are 0.

| Vehicle field | Meaning |
|---|---|
| `vehicle_index`, `vehicle_id` | Position in `vehicles[]` and a string id |
| `vehicle_type`, `vehicle_type_conf`, `vehicle_conf` | Class and confidences |
| `vehicle_type_source` | `detector` (unified model), `coco_yolo`, `heuristic_aspect` or `plate_only` |
| `vehicle_color {name, hex, share, source}`, `vehicle_color_name` | Colour estimate |
| `vehicle_bbox` | Box object (below) or `null` for a plate without a vehicle |
| `plate`, `plates[]` | Best plate of this vehicle and all its plates |

| Plate field | Meaning |
|---|---|
| `plate_conf`, `plate_bbox` | Detector confidence and box object |
| `plate_text`, `plate_text_raw` | Corrected/normalised text and the raw OCR text |
| `ocr_conf`, `ocr_min_char_prob` | Calibrated OCR confidence and weakest character probability |
| `valid_format`, `plate_format` | Indian format check and which format |
| `read_status` | `read`, `uncertain`, `unreadable`, `not_a_plate`, `ocr_disabled` |
| `verifier_score` | Plate verifier probability (null without a verifier) |
| `state_code`, `state_name`, `rto_code` | For example `KA`, `Karnataka`, `KA05` |
| `vehicle_index` | Owning vehicle, or `null` |

Box object: `x1, y1, x2, y2, width, height` (integer pixels), `cx, cy`, the
same corners normalised (`x1_norm` ... 0-1, 4 decimals) and in percent
(`x1_pct` ... 2 decimals).

### Camera status

`{"state": {"state": "streaming"}, "fps_in", "frames_total", "frames_dropped",
"reconnects", "last_frame_ms", "last_error", "width", "height"}`. The inner
`state` is one of `connecting`, `streaming`, `backoff` (plus `retry_in_ms`),
`stopped`, `failed` (plus `error`).

## 15. Admin endpoints

Everything under `/v1/admin/` needs an **admin key**; company keys get `403 forbidden`. The
dashboard uses the same calls. Paths in the tables are relative to `/v1/admin`.

### Companies and keys

| Method, path | Body, answer |
|---|---|
| `GET /companies` | `{"ok", "companies": [Company]}` |
| `POST /companies` | `{name, id?, contact?, requests_per_minute?, images_per_day?, max_cameras?, allow_lan?, expires_ms?}` → `201 {"ok", "company", "key": Key, "api_key": "anpr_...", "base_url", "docs_url"}`; `409` if the id exists or is still used by old cameras or events |
| `GET /companies/{id}` | `{"ok", "company", "usage": [{"day": "2026-12-23", ...Usage}], "base_url", "docs_url"}` (31 days, oldest first, no gaps) |
| `PATCH /companies/{id}` | any field of `POST` except `id`, plus `enabled` → `{"ok", "company"}` |
| `DELETE /companies/{id}?data=keep` | removes the company and its keys → `{"ok", "events_deleted", "files_deleted"}`; `data=delete` also deletes its events and pictures (default `keep`), and works later as well for a company that was removed without them |
| `POST /companies/{id}/keys` | `{name?}` → `201 {"ok", "key": Key, "api_key", "base_url", "docs_url"}` |
| `DELETE /companies/{id}/keys/{key_id}` | `{"ok"}`; the key stops working at once |

The complete key (`api_key`) is shown **only in the answer that creates it**; the server keeps a hash.
A company id has 1 to 23 characters of `a-z 0-9 -`, does not begin with `-`, and is not `admin`, `api`,
`upload` or `test`. It is made from the name when left out and never changes.

```bash
curl -s -X POST -H "X-API-Key: $ANPR_KEY" -H "Content-Type: application/json" "$ANPR_URL/v1/admin/companies" \
  -d '{"name":"Acme Vision","id":"acme","requests_per_minute":1200,"max_cameras":4}'
```
```python
new = api("POST", "/v1/admin/companies", json={"name": "Acme Vision", "id": "acme", "max_cameras": 4})
print("give to the company:", new["base_url"], new["api_key"], new["docs_url"])
```

* Company: `{"id", "name", "contact", "enabled", "state": "active"|"disabled"|"expired", "requests_per_minute",
  "images_per_day", "max_cameras", "allow_lan", "expires_ms", "created_ms", "last_used_ms", "keys": [Key], "cameras",
  "live_cameras", "today": Usage, "month": Usage}`. In the limits `0` = no limit.
* Key: `{"id", "name", "hint", "created_ms", "last_used_ms"}`; `hint` is the shortened key, such as `anpr_3f9c...a71b`.
* Usage: `{"requests", "images", "plates", "errors", "busy_ms"}`.

### Connections

| Method, path | Answer |
|---|---|
| `GET /connections` | `{"ok", "now_ms", "clients": [Client], "live": [LiveCamera], "webhooks": [Hook], "load": {"running", "waiting", "max_parallel", "max_queue", "rejected", "avg_ms"}}` |
| `GET /requests?company=&errors=true&limit=200` | `{"ok", "requests": [Call]}`, newest first (the last 2000 calls, kept in memory) |

* Client (seen in the last 15 minutes): `{"company", "company_name", "key", "ip", "agent", "first_seen_ms", "last_seen_ms",
  "requests", "last_minute", "errors", "last_error", "open_streams"}`. `company: null` = admin key. Wrong keys appear with
  `"key": null, "last_error": "unauthorized"`.
* Call: `{"ts_ms", "company", "key", "ip", "method", "path", "status", "ms", "bytes_in", "images", "plates", "error"}`.

### Database and settings

| Method, path | Body, answer |
|---|---|
| `GET /database` | `{"ok", "database": {...}, "disk": {"free_bytes", "total_bytes"} or null, "settings": Settings, "last_check": {"ok", "problems", "ts_ms"} or null}` |
| `POST /database/check` | reads the whole database → `{"ok", "healthy": true, "problems": []}` |
| `POST /database/optimize` | gives unused space back → `{"ok", "bytes_before", "bytes_after", "duration_ms"}` |
| `POST /database/cleanup` | `{older_than_days?}` deletes old events and pictures now, by the [same rules](DEPLOYMENT.md#8-backups-and-restore) as the hourly clean-up → `{"ok", "report": {...}}` |
| `GET /database/backups` | `{"ok", "backups": [{"name", "bytes", "created_ms", "automatic"}]}`, newest first |
| `POST /database/backups` | makes a backup while the server runs → `201 {"ok", "backup": {...}}` |
| `GET /database/backups/{name}`, `DELETE ...` | download, delete |
| `POST /database/backups/{name}/restore` | restored at the next start of the service → `{"ok", "restart_needed": true}` |
| `DELETE /database/restore` | cancels a restore that has not happened yet → `{"ok"}` |
| `GET /settings`, `PATCH /settings` | `{"ok", "settings": Settings, "defaults": Settings}` |

* `database` has the size, the row counts of all tables, connections, the time of the oldest and newest event, folders, the
  last clean-up and a planned restore.
* Settings: `{"retention_days", "max_evidence_gb", "backup_every_hours", "backup_keep"}`, `0` = off. Values changed here are
  kept in the database and win over `anpr.toml`; `null` goes back to the value of the file (`defaults`). A name that does not
  exist answers `422` and changes nothing.
* The first automatic backup is made right after the first start, the next ones `backup_every_hours` after the last.
* A backup holds events, companies, hashed keys, cameras, watch lists, webhooks and settings, but **not the pictures**. It contains
  camera addresses and webhook secrets: keep it like a password.

```bash
curl -s -X POST -H "X-API-Key: $ANPR_KEY" "$ANPR_URL/v1/admin/database/backups"
curl -s -X PATCH -H "X-API-Key: $ANPR_KEY" -H "Content-Type: application/json" -d '{"retention_days":60}' "$ANPR_URL/v1/admin/settings"
```

### Filters for admin keys

`GET /v1/events` and `GET /v1/stats` accept `company=<id>`. In all other calls an admin key uses the complete camera id
(`acme.gate-1`).
