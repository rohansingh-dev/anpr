# Indian ANPR: number plates, vehicle type and colour, behind a REST API

**Backend team: start with [SETUP.md](SETUP.md)** (build, run, measure, and what is not in the repository).

A single binary, `anpr` (Rust + ONNX Runtime), that reads Indian number plates from
IP cameras or uploaded images. It returns the plate text with the state and RTO, the
vehicle type (car, motorcycle, auto-rickshaw, tempo, truck, bus, bicycle, other) and the
vehicle colour. It serves a REST API, a live event stream, webhooks and an operator
dashboard on any IP address or domain. The same binary runs on a GPU server, a plain
CPU box or a Raspberry Pi 5. Only the model files and the config change.

The Python package `anpr/` is the previous implementation. It is kept because the
training tools and tests use its plate rules. Its scripts, configs and old web
dashboards are in `_archive/`. The production runtime is `anpr-rs/`.

## Quick start

```bash
cd anpr-rs
cargo build --release -p anpr-server                       # CPU (Linux, Windows, macOS)
cargo build --release -p anpr-server --features directml   # Windows + any DX12 GPU (NVIDIA/AMD/Intel)
cargo build --release -p anpr-server --features cuda       # Linux/Windows + NVIDIA CUDA 12 / cuDNN 9

./target/release/anpr init-config anpr.toml   # commented config; edit model paths, cameras
./target/release/anpr check -c anpr.toml      # loads every model, looks for ffmpeg
./target/release/anpr serve -c anpr.toml      # http://<this machine>:8090
```

On first start an API key is written to `data/api_key.txt` (or set `auth.api_keys` /
`ANPR_API_KEYS`). Send it as `X-API-Key: <key>` or `Authorization: Bearer <key>`.
Live cameras need `ffmpeg` on the PATH; the image API does not.

On Windows, after the build, double-click `run_project.bat` in the project folder. On
first run it writes `anpr.toml` there, set to this machine only (set `host = "0.0.0.0"`
to reach the server by IP). It then starts the server in its window and opens the
dashboard. Press Ctrl+C in that window to stop it.

Other commands: `anpr detect img1.jpg img2.jpg [--json] [--annotate out.jpg]`,
`anpr bench --image frame.jpg`, `anpr gen-key`.

## Reaching it by IP or domain

| Want | Set |
|---|---|
| Other machines on the LAN | `server.host = "0.0.0.0"` (default), open the port in the firewall |
| This machine only | `server.host = "127.0.0.1"` |
| A domain with HTTPS | run behind Caddy or nginx (`anpr-rs/deploy/caddy/Caddyfile`, `deploy/nginx/anpr.conf`) and set `server.public_base_url = "https://anpr.example.com"` so returned media links use it |
| Built-in HTTPS | `server.tls_cert` / `server.tls_key` (PEM) |

Install as a service with `anpr-rs/deploy/linux/install.sh` (systemd), `deploy/windows/install-service.ps1`,
`deploy/docker/docker-compose.yml` or `deploy/raspberry-pi/setup.sh`.

## Giving it to VMS companies

A VMS company connects its software with two things: the **base URL** of this server and
**its own API key**. It sends pictures as JSON and gets the plates and vehicles as JSON.

1. Open the dashboard, page **Companies**, **Add company**. The key is shown once, with a
   message that you can copy and send: base URL, key and the address of the guide.
2. The company sends the pictures of its cameras: `POST /v1/live` for running video (4 to 10
   pictures per second and camera), `POST /v1/detect` for single pictures. The guide for its
   developers is at `<base URL>/docs`, with programs in Python, C#, JavaScript and curl
   (also `anpr-rs/docs/VMS_API.md` and `anpr-rs/docs/samples/`).
3. Set limits per company (calls per minute, pictures per day, cameras, end date), see its
   use, switch it off, or take a key away; that works at once.

```bash
curl -H "X-API-Key: <key of the company>" -H "Content-Type: application/json" \
     -d '{"camera_id": "gate-1", "ts_ms": 1798014601123, "image_base64": "/9j/4AAQ..."}' $BASE/v1/live
# {"ok": true, "camera_id": "acme.gate-1", "analysed": true,
#  "results": [{"plate": "KA05MN1234", "status": "confirmed", "vehicle": "car", "color": "white",
#               "vehicle_box": [601, 300, 1204, 760], "plate_box": [812, 640, 1010, 702], "track_id": 7}],
#  "events": [ ...each vehicle once, when it is finished... ]}
```

A company sees only its own cameras, events, pictures, watch list and webhooks. The page
**Connections** shows who is calling right now, the live cameras and every refused call; the
page **Database** has size, health check, clean-up, automatic backups and restore.

The base URL must be reachable for the company: set `server.public_base_url` and use HTTPS
(section above) before giving it out.

## API in one minute

```bash
KEY=$(cat data/api_key.txt); BASE=http://192.168.1.50:8090

# one image -> every vehicle (type, colour, box) and plate (text, state, box, status)
curl -H "X-API-Key: $KEY" -F image=@frame.jpg $BASE/v1/detect

# add an RTSP camera (starts immediately; credentials are masked in every response)
curl -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"id":"gate1","url":"rtsp://user:pass@10.0.0.20:554/Streaming/Channels/102","fps":6}' $BASE/v1/cameras

# confirmed plates as they happen (Server-Sent Events: plate, alert, vehicle, camera)
curl -N "$BASE/v1/events/stream?api_key=$KEY"

# search history
curl -H "X-API-Key: $KEY" "$BASE/v1/events?plate=KA05MN1234&fuzzy=1&confirmed_only=1"
```

Also: companies and keys, live cameras by pictures, camera CRUD, start/stop, snapshot, live `frame.jpg` and MJPEG preview, watchlist
(alerts), signed webhooks (HMAC-SHA256, retries), `/v1/stats`, Prometheus `/metrics`,
and the dashboard at `/`. Full reference: `anpr-rs/docs/API.md`.

## No more invented plate numbers

The old service OCR'd every box the detector found. On the field cameras, 70% of its
"plates" were asphalt, foliage, vests or wheels. Its language-model OCR then invented
valid-looking numbers for them (`KL07CD7771` 58 times), and it also invented a number
for every unreadable real plate. A plate now has to pass every layer below:

1. **Geometry:** too small or wrongly shaped boxes are dropped.
2. **Static zones** (live): a spot that keeps "detecting" at the same place for 45 s
   is ignored (cracks, signs, painted text).
3. **Motion** (live): the plate area must overlap recent motion.
4. **Plate verifier:** two tiny CNNs reject non-plates *before* OCR. On held-out field
   data they kept 91% of real plates and rejected 98% of the false boxes. Combined with
   layer 5, none of 140 held-out non-plate boxes got a number; the old service gave
   97% of them one.
5. **OCR acceptance:** valid Indian format, calibrated confidence ≥ 0.5, weakest
   character ≥ 0.65. Only such a read gets the status `read`. Anything else is marked
   `unreadable` or `uncertain`; `plate_text` still shows what an `uncertain` read looked
   like, so always check `read_status`.
6. **Confirmation** (live): at least 2 agreeing reads from a plate that moved or sits
   on a vehicle. (1 near-certain read is enough with the large OCR; the default fast OCR
   never claims to be that certain.)

Only **confirmed** plates fire webhooks, watchlist alerts and the SSE `plate` event.
Everything else is still stored with `plate_status: "unconfirmed"` for review. Every
threshold is in `[gate]` in the config.

**How well it reads:** on single photos of 357 cars it had never seen, the fast OCR gives
85% the right number and 2.5% a wrong one (the model before: 33% and 14%). On infrared gate cameras
like the ones it was trained on it is 89%, on other photos 75%. That is why a live camera confirms a
number only after two agreeing reads. In 2,989 test pictures nothing that is no plate got a number.
Wide road views remain the limit: about 7 of 10 plates are found there (Raspberry Pi: between 5 and
6), but most are too small for anybody to read. Tests, limits and the raw numbers:
`anpr-rs/docs/ACCURACY.md`.

## Models (`models/`)

| File | What | Where it fits |
|---|---|---|
| `vehicle_dfine_s.onnx` | stage 1, vehicles: car, motorcycle, auto-rickshaw, tempo, truck, bus, bicycle, other (640 px) | servers, GPU recommended |
| `plate_dfine_s.onnx` | stage 2, plates: searched inside the vehicles (whole frame in `full_frame` mode) | servers, GPU recommended |
| `person_dfine_s.onnx` | recognises people: removes "vehicles" that are only a person | servers |
| `vehicle_color.onnx` | vehicle colour | everywhere |
| `vehicle_dfine_n_416.onnx`, `plate_dfine_n.onnx` | the small versions of the first two (416 and 640 px) | Raspberry Pi, not tried on a real one yet |
| `plate_verifier.onnx` | plate or not: average of two CNNs (0.36 M params each, ~1 ms) | everywhere |
| `plate_ocr_lite.onnx` | fast OCR, two small networks in one file; gives no number on unreadable plates | default everywhere |
| `anpr_ocr_nrtr.onnx` | large PP-OCRv5 OCR, ~0.13 s/plate on GPU (DirectML) | GPU servers |

Without `models.color` the colour comes from a simple rule (HSV), which is much less accurate. Pictures without
colour (infrared at night) always give `unknown`. Licences of all models: `LICENCES.md`.

## Repository layout

```
anpr-rs/              Rust workspace (production)
  crates/anpr-core    ONNX inference: detector, verifier, OCR, colour, false-positive gates
  crates/anpr-plate   Indian plate rules: formats, states/RTO, OCR confusions, voting
  crates/anpr-track   vehicle-centric tracker, OCR scheduling, event emission
  crates/anpr-camera  ffmpeg RTSP/file ingestion, reconnects, motion gate
  crates/anpr-store   SQLite events/watchlist/cameras/companies, evidence files, retention, backups, webhooks
  crates/anpr-server  the `anpr` binary: config, REST API, companies, live cameras, dashboard
  deploy/  docs/      service files (systemd, Windows, Docker, Pi, Caddy, nginx) and guides
  tools/              end-to-end checks of a built server: e2e_check.py, company_api_check.py
models/               ONNX models (+ .json of the verifier, with its threshold, and of the fast OCR)
training/             Python: dataset building, detector/OCR/verifier training, export, evaluation
  weights/            base weights that training starts from (yolo26n.pt, yolo26s.pt: AGPL-3.0, old detectors only)
  hardneg/            labels made for this project: field-camera photos, and plates / look-alikes on
                      road-camera frames (sorted by AI judges, see its README); the verifier's crop cache
datasets/             training and test data (table below)
evidence/live/        field-camera photos; hardneg/ stores their full paths, so do not move them
runs/                 the training runs behind the current models (see runs/README.md)
anpr/  configs/       previous Python implementation, used by training tools and tests
tests/                tests for anpr/
docs/                 project notes
_archive/             old scripts, configs, reviews, logs and web dashboards (see its README.md)
```

## Datasets (`datasets/`)

| Folder | What | Used by |
|---|---|---|
| `typed/` | 29,015 images: plates and 7 vehicle types | plate verifier; source of `det8/` |
| `uvh26/` | UVH-26 Indian CCTV frames | source of `det8/`; accuracy test sets |
| `det8/` | `typed/` + `uvh26/` + hard negatives, 34,900 images | `train_det8.py` default; source of `veh7/` |
| `veh7/` | vehicles only, 22,436 images | vehicle detector (stage 1) |
| `plate_crops/` | 19,000 model inputs as the server makes them: vehicle crops packed into 640 px images. Made from `det8/` and `uvh26/`, can be rebuilt in 8 minutes | plate detectors (stage 2) |
| `ocr_real/` | 18,800 real plates with their text, plates nobody can read and look-alikes; 542 numbers are held out for tests (see its README) | fast OCR |
| `plate_exam/` | the test of 2026-12-23: pictures, plates and numbers no model was trained on (see its README) | `eval_false_plates.py`; never train on it |
| `ocr_plates/`, `ocr_data/`, `ocr_pseudo/`, `review_queue/` | the older OCR lists: mostly drawn plates, and test lists that share numbers with the training lists | the first fast OCR and the large OCR; the Rust plate-rule tests read the labels |

The older OCR lists use relative paths, so keep those four folders side by side. `det8.yaml`,
`veh7.yaml`, `typed.yaml` and `plate_crops.yaml` store the full project path: update their `path:`
line if the project folder moves.

## Training (Python, GPU)

| Step | Script |
|---|---|
| Typed detection data (plates + 7 types) | `training/build_typed_dataset.py`, `refine_typed_labels.py`, `fetch_uvh26.py`, `build_det_dataset.py`. The first one needs its old source sets, which are no longer here; `datasets/typed/` is complete without them |
| Vehicle detector (stage 1) | `training/build_vehicle_dataset.py`, then `training/train_dfine.py` (setup and commands at the top of the file; it never writes to `models/`) |
| False plates, recall and right numbers | `training/eval_false_plates.py` (runs `anpr detect --json` over image sets; the full test is in `datasets/plate_exam/`) |
| Plate detectors (stage 2) | `training/build_plate_crops.py` (makes `datasets/plate_crops/`; the steps are at the top of the file), then `training/train_dfine.py` |
| Vehicle colour | `training/train_vehicle_color.py` (`label`, then `train`) |
| Old detectors (Ultralytics, AGPL-3.0; not for new models) | `training/train_det8.py`, `training/train_plate_crops.py` |
| Plate verifier | `training/train_plate_verifier.py --out DIR` (uses the labels in `training/hardneg/`; temporal field split) |
| Fast OCR | `training/train_plate_ocr_lite.py --out DIR` (its training pictures: `ocr_plates.py`, `cut_characters.py`); `--compare old=A.onnx new=B.onnx` tests files on numbers that no version of the fast OCR was trained on |
| Export / INT8 / evaluation | `training/export_models.py`, `optimize_onnx.py`, `eval_detector.py`, `eval_ocr.py` |

## Licences

The full list, with what is still open, is in `LICENCES.md`; changes per version are in `CHANGELOG.md`.

- D-FINE (all detectors of the server version): Apache-2.0. The licence text is in `models/LICENSE-APACHE-2.0.txt`.
- **The Raspberry Pi models were made with Ultralytics YOLO (AGPL-3.0): do not sell them in a closed product.** Some
  training scripts still use Ultralytics to make labels. The Rust program does not depend on it.
- UVH-26 (IISc Bengaluru) vehicle data: CC BY 4.0. Attribution is in
  `datasets/uvh26/ATTRIBUTION.txt`.
- PaddleOCR / PP-OCR models: Apache-2.0. ONNX Runtime: MIT.
