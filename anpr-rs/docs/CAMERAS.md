# Cameras: stream URLs and ANPR settings

How to connect IP cameras to `anpr` and how to set them up so plates are
readable. Applies to every deployment (server, mini PC, Raspberry Pi).

* [1. Adding a camera](#1-adding-a-camera)
* [2. Stream URLs by vendor](#2-stream-urls-by-vendor)
* [3. Main stream or substream](#3-main-stream-or-substream)
* [4. Camera settings for ANPR](#4-camera-settings-for-anpr)
* [5. Mounting and framing](#5-mounting-and-framing)
* [6. Network and security](#6-network-and-security)
* [7. Commissioning checklist](#7-commissioning-checklist)
* [8. Troubleshooting](#8-troubleshooting)

Items marked *(unverified)* come from vendor documentation or community
sources and were not tested with real devices for this guide. Firmware
differs between models and regions: if a URL does not work, read the stream
URI from the camera itself (ONVIF, section 2.7).

---

## 1. Adding a camera

This page is about cameras that the server reads itself. When a VMS already has the video,
it can send the pictures to `POST /v1/live` instead; then nothing has to be set up here (see
[VMS_API.md](VMS_API.md)). Sections 3 to 5 on size, settings and mounting apply to both.

A camera is a stream URL plus a few settings. Either add it to `anpr.toml`
(the config is applied at every start) or create it at run time through the
API (stored in the database, survives restarts):

```bash
curl -X POST "http://anpr-host:8090/v1/cameras" \
  -H "X-API-Key: $ANPR_KEY" -H "Content-Type: application/json" \
  -d '{"id":"gate1","name":"Main gate entry",
       "url":"rtsp://anpr:S3cretPass@192.168.1.20:554/Streaming/Channels/101",
       "fps":6,"roi":[0.0,0.3,1.0,1.0]}'
```

```toml
[[cameras]]
id = "gate1"                      # 1-64 chars: A-Z a-z 0-9 - _ .
name = "Main gate entry"
url = "rtsp://anpr:S3cretPass@192.168.1.20:554/Streaming/Channels/101"
fps = 6                           # frames ANALYSED per second (0.2-30)
roi = [0.0, 0.3, 1.0, 1.0]        # normalised [x1, y1, x2, y2]; detection runs only inside
rtsp_transport = "tcp"            # default
```

All camera keys are described in `deploy/anpr.example.toml`. The most
important ones:

| Key | Default | Notes |
|---|---|---|
| `url` | required | `rtsp://`, `rtsps://`, `http(s)://` (MJPEG/HLS), `rtmp(s)://`, `srt://`, `udp://`, `tcp://`, a file path or `file://` URL, `dshow://<name or index>` (Windows webcam), `v4l2:///dev/video0` (Linux webcam), `avfoundation://<index>` (macOS) or a bare webcam index such as `"0"` |
| `fps` | `stream.fps` (6) | Analysis rate. 4-6 is enough for ANPR; the tracker votes over several frames. Raspberry Pi: 2-4. |
| `roi` | whole frame | Region of interest. The detector only looks inside it, so a tight ROI is both faster and more accurate (fewer signboards, more pixels per plate). |
| `rtsp_transport` | `tcp` | `tcp` avoids the smeared/grey frames that UDP packet loss causes. `udp`, `udp_multicast`, `http`, `https` and `auto` (TCP first, then alternate) are also accepted. |
| `width`, `height` | native | Rescales after decoding. It does **not** reduce decoding cost; lower the resolution in the camera instead. |
| `hwaccel` | none | ffmpeg hardware decoding: `auto`, `cuda`, `qsv`, `vaapi`, `d3d11va`, or `v4l2m2m` (Raspberry Pi 4, H.264). Falls back to software decoding if it fails to start. |
| `require_vehicle`, `min_motion`, `static_zones` | from `[gate]` | Per-camera overrides of the false-positive gate. |

Special characters in the user name or password must be percent-encoded in
the URL (`@` -> `%40`, `#` -> `%23`, `:` -> `%3A`, `/` -> `%2F`, `?` -> `%3F`,
`%` -> `%25`). Simpler: create a dedicated camera user with a long
letters-and-digits password. The API and logs show URLs with the password
masked (`rtsp://anpr:***@...`); `GET /v1/cameras/{id}` never returns it.

After adding a camera, check it:

```bash
curl -s -H "X-API-Key: $ANPR_KEY" http://anpr-host:8090/v1/cameras/gate1 | python3 -m json.tool
# "status": {"state": {"state": "streaming"}, "fps_in": ..., "width": 1920, "height": 1080, ...}
# live view with detections (browser): http://anpr-host:8090/v1/cameras/gate1/mjpeg?api_key=<key>
```

Test a URL directly from the ANPR host before blaming the service (quote the
URL: `&` and `?` mean something to the shell):

```bash
ffprobe -hide_banner -rtsp_transport tcp -i "rtsp://anpr:S3cretPass@192.168.1.20:554/Streaming/Channels/101"
# expect: Stream #0:0: Video: h264 (Main), yuvj420p, 1920x1080, 12 fps ...
```

## 2. Stream URLs by vendor

`<user>`, `<pass>` and `<ip>` are placeholders; RTSP's default port is 554.
"Main" is the full-resolution stream, "sub" the low-resolution second stream.

### 2.1 Hikvision (and many Hikvision-OEM brands)

| Stream | URL |
|---|---|
| Main | `rtsp://<user>:<pass>@<ip>:554/Streaming/Channels/101` |
| Sub | `rtsp://<user>:<pass>@<ip>:554/Streaming/Channels/102` |
| Third (if enabled) | `rtsp://<user>:<pass>@<ip>:554/Streaming/Channels/103` |
| NVR, channel N | `rtsp://<user>:<pass>@<nvr-ip>:554/Streaming/Channels/N01` (main), `N02` (sub); e.g. channel 4 = `401` / `402` |
| Older firmware | `rtsp://<user>:<pass>@<ip>:554/h264/ch1/main/av_stream` (sub: `.../ch1/sub/av_stream`) |

Notes: some hybrid/older NVRs number IP channels from 33 (`3301`) *(unverified;
check the NVR's channel list)*. Hikvision locks an account for a while after
repeated failed logins, and a wrong password in `anpr` keeps retrying (with
backoff up to 30 s), so check the password with `ffprobe` first. Turn off
**H.264+/H.265+** for the stream ANPR uses (section 4).

### 2.2 Dahua

| Stream | URL |
|---|---|
| Main | `rtsp://<user>:<pass>@<ip>:554/cam/realmonitor?channel=1&subtype=0` |
| Sub | `rtsp://<user>:<pass>@<ip>:554/cam/realmonitor?channel=1&subtype=1` |
| Extra stream 2 (if available) | `...&subtype=2` |
| NVR, channel N | `rtsp://<user>:<pass>@<nvr-ip>:554/cam/realmonitor?channel=N&subtype=0` |

The `&` is fine inside a TOML string or JSON; quote the URL in shell commands.
Dahua firmware also locks accounts after repeated login failures. Turn off
**Smart Codec** for the ANPR stream.

### 2.3 CP Plus

CP Plus sells several product lines. Many professional IP cameras and NVRs
(for example the CP-UNC / CP-UNR series) run Dahua-based firmware and use the
**Dahua URL format** above (`/cam/realmonitor?channel=1&subtype=0`)
*(unverified for every model)*. Other lines, including the consumer Wi-Fi
cameras, use different firmware; RTSP paths reported by users such as
`rtsp://<user>:<pass>@<ip>:5543/live/channel1` are *unverified*. For any CP
Plus device, confirm the URL with ONVIF (section 2.7) or the vendor's
documentation for that exact model.

### 2.4 Uniview (UNV)

| Stream | URL |
|---|---|
| Main | `rtsp://<user>:<pass>@<ip>:554/media/video1` |
| Sub | `rtsp://<user>:<pass>@<ip>:554/media/video2` |
| Third | `rtsp://<user>:<pass>@<ip>:554/media/video3` |
| NVR, channel N | `rtsp://<user>:<pass>@<nvr-ip>:554/unicast/c<N>/s0/live` (main), `.../c<N>/s1/live` (sub) |

### 2.5 Axis

Axis cameras build the stream from URL parameters:

```text
rtsp://<user>:<pass>@<ip>/axis-media/media.amp?videocodec=h264&resolution=1920x1080&fps=12
rtsp://<user>:<pass>@<ip>/axis-media/media.amp?streamprofile=ANPR     # a stream profile defined in the camera
rtsp://<user>:<pass>@<ip>/axis-media/media.amp?camera=2&videocodec=h264  # channel 2 of a multi-channel device
```

A named stream profile keeps the ANPR settings (resolution, fps, GOP,
compression) in the camera, which is easier to audit than URL parameters.

### 2.6 Hanwha Vision (Wisenet)

| Stream | URL |
|---|---|
| Camera, profile N | `rtsp://<user>:<pass>@<ip>:554/profile<N>/media.smp` |
| Multi-sensor camera, sensor S (from 0) | `rtsp://<user>:<pass>@<ip>:554/<S>/profile<N>/media.smp` |
| NVR | `/LiveChannel/<channel>/media.smp` with a profile selector that depends on the NVR firmware *(unverified)* |

The profile numbers are the entries of the camera's video profile list
(Setup -> Video profile); which number is H.264 at which resolution depends on
the model, so look it up there (or create a dedicated "ANPR" H.264 profile).

### 2.7 Any ONVIF camera

Every ONVIF Profile S device reports its stream URLs. Read them with a tool
such as ONVIF Device Manager (Windows) or your VMS's camera discovery, and use
the RTSP URI of the profile you want, adding `<user>:<pass>@` after
`rtsp://`. Some vendors require a separate ONVIF user (Hikvision does: it is
created under Network -> Advanced -> Integration Protocol).

### 2.8 Pulling streams from an NVR or VMS

Taking the stream from an NVR works and saves camera sessions, but adds
latency, makes the NVR a dependency, and NVRs limit how many remote streams
they relay. Prefer connecting `anpr` directly to the camera; most cameras
accept several simultaneous RTSP clients. VMS software that can be changed sends
its pictures to `POST /v1/live` and gets plates and boxes back in the answer.

A **company** may add cameras with its own key, with these differences: only `rtsp://`, `http://`
and `https://` addresses, over TCP; no private address unless you allow it for
the company (**Companies**, "local network"); at most 3840x2160 (larger pictures are scaled down, those with
more than about twice as many pixels refused) and 15 fps; and as many as its limit says, but never more than 100. Its camera ids start with the company: `acme.gate-1`. When you enter a
camera with such an id yourself, the rules for addresses hold as well (a video file is allowed), and its
pictures count for the company's pictures per day.

## 3. Main stream or substream

The rule: **the plate must be at least about 100 pixels wide in the stream
that `anpr` decodes** (130 px or more for two-line plates, whose characters
are half as tall). Below that, OCR accuracy drops quickly.

* Substreams are usually 640x360, 704x576 (D1) or 1280x720. They are only
  enough when the camera is framed tightly on one lane at a short distance.
* For most installations use the **main stream at 1920x1080** (or a third
  stream at 1280x720 if the plate is still >= 100 px there) with the camera's
  frame rate reduced to **10-15 fps**. ANPR analyses only `fps` frames per
  second, but every frame of the stream must be decoded, so decoding cost
  follows the camera's frame rate and resolution, not `stream.fps`.
* Do not use 4K/8 MP streams for ANPR unless one camera must cover several
  lanes: decoding 4K costs about four times as much CPU as 1080p.
* H.264 is cheaper to decode than H.265 in software, and it is the codec the
  Raspberry Pi 4 can decode in hardware for `anpr` (`hwaccel = "v4l2m2m"`).
  Use H.264 unless bandwidth forces H.265.

How wide a scene one camera can cover, for 100 px per plate:

| Stream width | Car plate, 500 mm (200 px/m) | Two-wheeler rear plate, 200 mm (500 px/m) |
|---|---|---|
| 1920 px | 9.6 m (about 2.5 lanes) | 3.8 m (one lane) |
| 1280 px | 6.4 m | 2.6 m |
| 704 px | 3.5 m | 1.4 m |

Formula: maximum scene width at the plate (m) = stream width (px) / (100 px /
plate width (m)). Plate sizes are the common Indian HSRP sizes (cars
500 x 120 mm or 340 x 200 mm; two- and three-wheeler rear plates 200 x 100 mm);
check the current rules for your vehicle mix and size the scene for the
**smallest** plate you must read.

## 4. Camera settings for ANPR

These settings matter more than any model or software setting. Change them in
the camera's web UI (names vary slightly by vendor) for the stream `anpr` uses.

| Setting | Recommended | Why |
|---|---|---|
| Shutter (exposure time) | **1/1000 s or faster** for moving traffic; 1/500 s is the slowest acceptable at gates with vehicles at walking speed; 1/2000 s or faster above about 60 km/h | Motion blur. A fixed (manual) shutter or a "shutter limit" in auto mode; never "auto" without a limit, which drops to 1/25 s at night. |
| Gain / AGC | Limit it (for example to about 50-70 %) | Fast shutters at night need light, not gain: high gain adds noise that OCR misreads. |
| Illumination | IR (850 nm) or white light aimed at the plate zone | Required for fast shutters at night. |
| IR intensity / smart IR | Reduce until the plate is not white at night | Indian HSRP plates are retro-reflective: full IR at short range turns the plate into a white rectangle. Check at night with real vehicles. |
| Day/night | Auto, or night mode (black and white) with IR | Colour at night is noisy; black and white with IR reads better. |
| WDR | Off, or the lowest level that works | Multi-exposure WDR merges several exposures and can produce ghosting on moving vehicles. Enable only for strong backlight (exit lanes facing the sun) and verify with moving traffic. |
| BLC / HLC | HLC (highlight compensation) at night if headlights flare | Masks headlight glare around the plate. |
| Noise reduction (3D DNR) | Low (about 30-50 % or lower) | Strong temporal noise reduction smears moving characters. |
| Sharpness | Default or slightly lower | Over-sharpening creates halos around characters. |
| Focus | Manual / fixed, focused on the plate zone **at night with IR on** | IR light focuses at a slightly different distance; lock focus after setting it. |
| Codec | H.264 (High or Main profile) | Cheapest to decode, broadest hardware decode support. |
| H.264+ / H.265+ / Smart Codec / Zip-stream | **Off** | These lower quality and stretch the keyframe interval in "static" scenes, which hurts exactly when a vehicle enters. |
| Bitrate | CBR (or VBR with a high quality cap), about 4 Mbps for 1080p at 10-15 fps | Low bitrates blur fine plate detail. |
| Keyframe (I-frame) interval | 1-2 seconds (for example 12-25 at 12 fps) | Faster recovery after packet loss or a reconnect. |
| Frame rate | 10-15 fps | See section 3: decoding cost follows the camera fps. |
| Time | NTP enabled | For the camera's own overlay and recordings. `anpr` timestamps events with the server clock, which must be NTP-synchronised too. |
| On-screen text (OSD) | Away from the plate zone, or off | OSD text inside the ROI can be detected as a plate. |

Shutter and motion blur: blur in pixels = speed (m/s) x exposure (s) x pixel
density (px/m). At 200 px/m (a car plate 100 px wide):

| Speed | 1/250 s | 1/500 s | 1/1000 s | 1/2000 s |
|---|---|---|---|---|
| 10 km/h (gate) | 2.2 px | 1.1 px | 0.6 px | 0.3 px |
| 30 km/h | 6.7 px | 3.3 px | 1.7 px | 0.8 px |
| 60 km/h | 13 px | 6.7 px | 3.3 px | 1.7 px |
| 100 km/h | 22 px | 11 px | 5.6 px | 2.8 px |

Aim for 2 px of blur or less. Faster shutters need more light (IR or white
illumination), which is why dedicated ANPR cameras have strong built-in
illuminators.

## 5. Mounting and framing

* **Angles:** keep the camera within about **30 degrees** of the vehicle's
  direction of travel, horizontally and vertically. Steeper angles shorten and
  skew the characters. At gates, mount at about 1-1.5 m beside the lane;
  on poles or gantries use a longer focal length so the vertical angle stays
  under 30 degrees.
* **One camera per direction.** Rear plates on two-wheelers and the front
  plates of cars are the most readable; decide which plate you read and point
  the camera at it.
* **Capture zone:** the plate should cross the frame over several analysed
  frames (at 6 fps a vehicle at 30 km/h moves about 1.4 m between frames).
  Place the zone where vehicles slow down (barrier, speed breaker, bend).
* **ROI:** set `roi` to the lane(s) at plate height. Exclude sky, footpaths,
  signboards, parked vehicles and timestamp overlays.
* **Headlights:** avoid aiming straight at oncoming headlights; an angle
  of 10-20 degrees and HLC help.
* **Weather and sun:** use a sun shield, keep the low sun out of the frame,
  and avoid IR reflections from the housing window (dirty glass, spider webs
  near IR LEDs).
* **Vibration:** use rigid mounts; pole sway blurs plates at long focal lengths.

## 6. Network and security

* Wired PoE to the camera, fixed IP address (or a DHCP reservation).
* Put cameras on their own VLAN without internet access; allow only the
  `anpr` host (and the NVR) to reach RTSP port 554.
* Create a **view-only user** for `anpr`; never use the admin account in an
  RTSP URL. Change default passwords and update firmware.
* Disable cloud/P2P services (Hik-Connect, DMSS/Easy4ip, etc.) on cameras that
  are only used locally.
* Budget about 2-6 Mbps per 1080p H.264 stream on the path between the
  cameras and the `anpr` host.
* `rtsp_transport = "tcp"` (the default) is the most reliable over switches
  and VPN links. Use `udp` only on a clean LAN if TCP causes problems.

## 7. Commissioning checklist

1. `ffprobe` the URL from the ANPR host: correct codec (H.264), resolution, fps.
2. Add the camera with an ROI; `GET /v1/cameras/{id}` shows `streaming`.
3. Open the MJPEG preview (`/v1/cameras/{id}/mjpeg?api_key=...`): boxes appear
   on vehicles and plates.
4. Measure a plate's width in a full frame (`/v1/cameras/{id}/frame.jpg?annotate=0`):
   at least 100 px.
5. Pause a frame of a moving vehicle: characters must be sharp (shutter).
6. Repeat 4-5 **at night** with IR on (plate not white, still sharp).
7. Drive test vehicles through; check `GET /v1/events?camera_id=<id>` for
   `"plate_status": "confirmed"` events with the right text.
8. Watch `anpr_frames_total` vs `anpr_frames_analysed_total` and the CPU load
   for a day (`/metrics`, docs/DEPLOYMENT.md).

## 8. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Camera state `backoff` / `connecting` forever | Wrong URL or credentials, port 554 blocked, or the camera's session limit reached. Look at `status.last_error` in `GET /v1/cameras/{id}` and test with `ffprobe` from the same host. |
| `401 Unauthorized` in `last_error` | Wrong user/password or not percent-encoded; account locked after failed attempts (wait, or unlock in the camera UI). |
| Grey or smeared frames, artefacts | Packet loss: use `rtsp_transport = "tcp"`, check cabling/Wi-Fi, lower the bitrate. |
| `fps_in` lower than expected | Camera frame rate set low, network congestion, or decoding at 100 % CPU (lower resolution/fps in the camera, enable `hwaccel`). |
| Vehicles detected but plates not read | Plate too small (< 100 px), motion blur (shutter), overexposed plate at night (IR), focus. Check a full frame. |
| Plates read at day but not at night | Shutter too slow in night mode, IR too strong/weak, focus shift: tune with real traffic at night. |
| Signboards or stickers produce plates | Tighten the ROI; keep `[gate]` defaults (verifier, valid format, motion, static zones); set `require_vehicle = true` for wide overview cameras. |
| Same vehicle reported twice | Vehicle stopped longer than `stream.tracker.max_missed_ms` out of view, or occluded; raise `dedupe_window_ms` if needed. |
| High CPU with few vehicles | Motion gate disabled or the ROI includes moving trees/traffic on another road; check `anpr_frames_analysed_total`. |
