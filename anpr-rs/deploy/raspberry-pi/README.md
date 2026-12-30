# ANPR on Raspberry Pi and other low-power ARM64 boards

> **Not tried on a real Pi yet.** The two small models, `vehicle_dfine_n_416.onnx` and `plate_dfine_n.onnx` (D-FINE,
> Apache-2.0, since 2026-12-30), were tested on a laptop only. There a picture takes about 1.5 times as long as with the models
> before them, so measure with `anpr bench` and lower `stream.fps` if needed.

This guide covers running `anpr` on a Raspberry Pi 4/5 (or a similar 64-bit ARM
board) as an always-on edge unit: one or two cameras, plates read on the device,
events and evidence stored locally and pushed to your systems by webhook.

Files in this folder:

| File | Purpose |
|---|---|
| `setup.sh` | One-shot installer for the Pi: platform checks, ONNX Runtime choice, then `deploy/linux/install.sh` (systemd service, user, directories, API key). |
| `anpr.pi.toml` | Edge configuration profile (CPU, 3 threads, motion gate, low fps, small evidence budget). Installed as `/etc/anpr/anpr.toml` on first install. |
| `quantize_models.py` | Workstation tool: INT8 detector (with an FP32 agreement check) and INT8 OCR. |
| `Dockerfile.cross`, `Cross.toml` | Cross-compiling from an x86-64 PC with [`cross`](https://github.com/cross-rs/cross). |

Values marked **TODO(measure)** have not been measured on Pi hardware yet. Fill
them in from `anpr bench` on your own units before you size a deployment.

---

## 1. What you need

| | Recommended | Works | Not supported |
|---|---|---|---|
| Board | Raspberry Pi 5, 8 GB | Pi 5 4 GB; Pi 4 4/8 GB (1 camera, low fps) | Pi 3, Zero 2 W (too little RAM/CPU), any 32-bit setup |
| OS | Raspberry Pi OS **64-bit** based on Debian 13 "Trixie", or Ubuntu Server 24.04+ arm64 | Raspberry Pi OS 64-bit "Bookworm" (uses the `load-dynamic` path, see section 3) | 32-bit Raspberry Pi OS (armhf), even on 64-bit hardware |
| Storage | USB 3 SSD or NVMe (Pi 5 M.2 HAT) for `/var/lib/anpr` | High-endurance microSD for the OS only | Plain microSD for the database and evidence (wears out) |
| Cooling | Official Active Cooler (Pi 5) / fan case (Pi 4) | Large passive heatsink case, indoors | Bare board in an enclosure |
| Power | Official PSU: Pi 5 27 W USB-C PD (5.1 V / 5 A), Pi 4 15.3 W (5.1 V / 3 A) | | Phone chargers and long thin cables (under-voltage) |
| Camera | IP camera with a **substream** you can set to 720p / 10-12 fps H.264 | | Analog/CVBS cameras without an encoder |

Other ARM64 boards (Rockchip RK3588 boards, NVIDIA Jetson in CPU mode, etc.)
work with the same steps when they run a 64-bit glibc Linux; check the glibc
version with `ldd --version` and follow section 3. Vendor NPUs (RKNN, Hailo,
Coral) are **not** used: inference runs on the CPU through ONNX Runtime.

A small x86-64 mini PC (for example Intel N100/N97 class) is often the better
choice for 3 or more cameras at a similar power budget; install it with
`deploy/linux/install.sh` like any Linux server.

## 2. Quick start (on the Pi)

Copy a release bundle (binary for `aarch64`, `models/`, `deploy/`, `docs/`) to the
Pi, or check out the repository there, then:

```bash
sudo bash deploy/raspberry-pi/setup.sh --binary ./anpr --models ./models
```

`setup.sh`:

1. refuses 32-bit kernels/userlands, warns on non-Pi boards and boards with
   less than ~3.5 GB RAM;
2. decides how ONNX Runtime is provided (`--ort auto|bundled|dynamic`, section 3);
   in `dynamic` mode it downloads the official `onnxruntime-linux-aarch64-<version>.tgz`
   from GitHub (default 1.31.1, or `--ort-tgz` for offline installs) and checks
   its SHA-256 (built in for 1.31.0, 1.31.1 and 1.32.0; `--ort-sha256` for
   other versions);
3. runs `deploy/linux/install.sh` with `anpr.pi.toml` as the initial config
   (systemd service `anpr`, user `anpr`, `/opt/anpr`, `/etc/anpr`, `/var/lib/anpr`,
   random API key in `/etc/anpr/anpr.env`, waits for `/v1/health`);
4. prints warnings for under-voltage/throttling, missing swap, data on the
   SD card, unsynchronised clock, and the CPU governor.

Re-running it upgrades the binary and models and keeps your config, key and data.
All options: `sudo bash deploy/raspberry-pi/setup.sh --help`.

After the install:

```bash
sudo grep ANPR_API_KEYS /etc/anpr/anpr.env          # your API key
curl -s http://127.0.0.1:8090/v1/health
sudoedit /etc/anpr/anpr.toml                         # add [[cameras]] (or use POST /v1/cameras)
sudo systemctl restart anpr && journalctl -u anpr -f
```

## 3. ONNX Runtime: bundled or `load-dynamic`

The `ort` crate used by `anpr` (pinned to `2.0.0-rc.15` with API level 31) offers
two ways to get ONNX Runtime:

* **Bundled (default build).** At build time `ort` downloads a prebuilt ONNX
  Runtime 1.31.0 for `aarch64-unknown-linux-gnu` (CPU) and links it statically
  into `anpr`. No extra files on the Pi. Those prebuilt binaries come from a
  recent toolchain, so plan for a **current OS**: Raspberry Pi OS based on
  Debian 13 (glibc 2.41) or Ubuntu 24.04+ (glibc 2.39). The exact minimum has
  not been measured (the `ort-sys` metadata lists download URLs and checksums
  only; glibc 2.39 / libstdc++ 13.2 is the working assumption). The binary
  itself tells you: on the Pi, `./anpr --version` either prints the version
  or fails at once with ``version `GLIBC_2.xx' not found``, and on any Linux
  machine `objdump -T anpr | grep -o 'GLIBC_[0-9.]*' | sort -V | tail -1`
  (and the same with `GLIBCXX_`) shows the newest version it needs.
* **`load-dynamic` (feature flag).** Nothing is linked at build time; at start-up
  `anpr` loads `libonnxruntime.so` from `ORT_DYLIB_PATH`. The library must be
  **ONNX Runtime 1.31 or newer** (older versions are rejected at start-up with
  "expected version >= '1.31.x'"); 1.31.x is the version this build was made
  for. Microsoft publishes `onnxruntime-linux-aarch64-<version>.tgz` on the
  [GitHub releases page](https://github.com/microsoft/onnxruntime/releases)
  (1.31.0, 1.31.1 and 1.32.0 all have it). Use this on Raspberry Pi OS
  **Bookworm** (glibc 2.36) and other older distributions. The symbol versions
  that `libonnxruntime.so.1.31.1` from that archive needs were read from the
  ELF file: at most `GLIBC_2.28`, `GLIBCXX_3.4.22` and `CXXABI_1.3.11`, which
  Bookworm (glibc 2.36, GCC 12 libstdc++), Bullseye and Ubuntu 20.04+ provide.
  *(Checked by inspecting the file, not by running it on a Pi.)*

`setup.sh --ort auto` picks `dynamic` when the binary was built with
`load-dynamic` (it looks for the `ORT_DYLIB_PATH` string in the binary) and
`bundled` otherwise. Before it changes anything it runs the binary once
(`anpr --version`); if this OS's glibc/libstdc++ is too old for it, it stops
with that message and tells you which build to use. `install.sh` runs the same
check on the copy it installs and keeps the installed binary when it fails.

Manual equivalent of the dynamic mode:

```bash
V=1.31.1
curl -fLO --proto '=https' --tlsv1.2 \
  "https://github.com/microsoft/onnxruntime/releases/download/v${V}/onnxruntime-linux-aarch64-${V}.tgz"
echo "5317505e2da99be65f8e2775ba3c2afd6d2961fd78aba1bd8f56159f48820c78  onnxruntime-linux-aarch64-${V}.tgz" \
  | sha256sum -c -                                  # SHA-256 of the official 1.31.1 asset
tar -xzf "onnxruntime-linux-aarch64-${V}.tgz"
sudo bash deploy/linux/install.sh --binary ./anpr --models ./models \
  --config deploy/raspberry-pi/anpr.pi.toml \
  --ort-lib "onnxruntime-linux-aarch64-${V}/lib"
# install.sh copies the library to /opt/anpr/lib and sets ORT_DYLIB_PATH in /etc/anpr/anpr.env
```

SHA-256 of the official `onnxruntime-linux-aarch64-<version>.tgz` assets (from
the GitHub release metadata; also built into `setup.sh`):

| Version | SHA-256 |
|---|---|
| 1.31.0 | `c5b8b3cca31f3d643a3b313b8f42e2d0f16a4fcefd02cda343d97bd5306afaab` |
| 1.31.1 | `5317505e2da99be65f8e2775ba3c2afd6d2961fd78aba1bd8f56159f48820c78` |
| 1.32.0 | `81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939` |

**XNNPACK:** none of the prebuilt ONNX Runtime archives that `ort` downloads
include the XNNPACK execution provider, so `--features xnnpack` fails to link
with the bundled runtime. It needs `load-dynamic` plus an ONNX Runtime that you
built yourself with `--use_xnnpack`; whether it beats the default CPU provider
for these models is unmeasured. The default CPU provider (MLAS) already has
ARM64 NEON kernels.

## 4. Getting an `aarch64` binary

Rust >= 1.92 (edition 2024) is required. The release profile uses LTO and one
codegen unit, which makes builds slow and memory hungry; the overrides below
trade a little runtime speed for a build that fits on a 4 GB board.

### A. Build on the Pi (simplest)

```bash
sudo apt-get update
sudo apt-get install -y build-essential pkg-config libssl-dev git curl
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
. "$HOME/.cargo/env"

# 4 GB boards: add temporary swap and reduce parallelism/LTO for the build
sudo fallocate -l 4G /swapfile-build && sudo chmod 600 /swapfile-build
sudo mkswap /swapfile-build && sudo swapon /swapfile-build
export CARGO_BUILD_JOBS=2 CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16

cargo build --release -p anpr-server                            # Trixie / Ubuntu 24.04+
# cargo build --release -p anpr-server --features load-dynamic  # Bookworm and older

sudo swapoff /swapfile-build && sudo rm /swapfile-build
ls -l target/release/anpr
```

Build time on a Pi 5: **TODO(measure)**. Building needs network access the first
time (crates and, for the bundled mode, the ONNX Runtime download, cached in
`~/.cache/ort.pyke.io`).

### B. Cross-compile on a PC with Docker Buildx

The service Dockerfile has an `export` stage that outputs only the binary. It
compiles natively on the build host with an aarch64 cross toolchain (no slow
emulation of `rustc`):

```bash
# from anpr-rs/ ; binary for Trixie / Ubuntu 24.04+ (bundled ONNX Runtime)
docker buildx build --platform linux/arm64 -f deploy/docker/Dockerfile \
  --target export --output type=local,dest=dist/linux-arm64 .

# binary for Bookworm: build against Bookworm's glibc, load ONNX Runtime at run time
docker buildx build --platform linux/arm64 -f deploy/docker/Dockerfile \
  --build-arg DEBIAN_RELEASE=bookworm --build-arg CARGO_FEATURES=load-dynamic \
  --target export --output type=local,dest=dist/linux-arm64-bookworm .
```

A binary only runs on systems whose glibc is at least as new as the one it was
built against, so build in the same Debian release as the Pi (or older).

### C. Cross-compile with `cross`

The stock `cross` images (older Ubuntu releases) are expected to be too old
to link the bundled ONNX Runtime, so this folder provides a Debian 13 based
image (this path has not been tested):

```bash
cargo install cross --git https://github.com/cross-rs/cross
docker build -t anpr-cross-aarch64:trixie -f deploy/raspberry-pi/Dockerfile.cross deploy/raspberry-pi
CROSS_CONFIG=deploy/raspberry-pi/Cross.toml \
  cross build --release -p anpr-server --target aarch64-unknown-linux-gnu
ls -l target/aarch64-unknown-linux-gnu/release/anpr
```

*(Path C has not been tested end to end in this repository; B is the
recommended cross build.)*

## 5. Edge profile and models

`anpr.pi.toml` is the starting point. The settings that matter most on a Pi:

| Setting | Pi value | Why |
|---|---|---|
| `engine.device` | `"cpu"` | No GPU execution provider on the Pi. |
| `engine.intra_threads` | `3` | Leaves one core for ffmpeg decoding, HTTP and the OS. |
| `engine.sessions_per_model` | `1` | One concurrent inference per model; more sessions only add memory and contention on 4 cores. |
| `models.vehicle_detector` | `vehicle_dfine_n_416.onnx` | Stage 1: finds the vehicles (8 types) at 416 px. Vehicles are large, so the small input loses little. |
| `models.detector` | `plate_dfine_n.onnx` | Stage 2: the nano plate detector, run only on the vehicle crops. |
| `models.ocr` | `plate_ocr_lite.onnx` | two small networks in one file; gives no number on unreadable plates. |
| `detect.mode` | `"vehicle_first"` | Plates are searched only inside vehicles: no plates on signs, walls or road. |
| `detect.max_vehicle_crops` | `9` | Up to 9 vehicles per frame fit one packed 3x3 plate run. |
| `models.verifier` | plate verifier | Small model that drops non-plates before OCR: fewer false reads and less OCR work. |
| `stream.fps` | `3.0` | Frames analysed per second per camera. 2-4 is enough for gates and slow traffic when the tracker votes over several frames. |
| `stream.motion.enabled` | `true` | Skips inference when nothing moves; the biggest saving for parking/gates. |
| `cameras.roi` | set it | Restrict detection to the lane; fewer pixels, fewer false plates. |
| `stream.tracker.max_ocr_per_track` | `3` | Caps OCR calls per vehicle. |
| `stream.save_annotated` | `false` | Saves CPU and storage; the full frame and plate crop are still saved. |
| `server.allow_image_url` | `false` | The edge unit never needs to download images for clients. |
| `storage.max_evidence_gb`, `retention_days` | `8`, `14` | Fits a small SSD; raise for larger disks. |

### Two stages: what runs per frame

In `vehicle_first` mode (the default) each analysed frame costs:

1. one vehicle-detector run over the frame (or the ROI), at 416 px on the Pi;
2. plate-detector runs on the vehicle crops, packed into one 640 px input:
   up to 9 vehicles per run in a 3x3 grid (vehicles narrower than about a
   third of the frame), or 4 per run in a 2x2 grid (up to about half the
   frame). Small, far vehicles are enlarged (up to `max_crop_upscale`), and no
   crop is ever drawn smaller than it would be in a whole-frame pass, so
   plates are seen at least as large as before;
3. vehicles wider than about half the frame: one gets its own run; two or
   more share one whole-frame plate run.

Frames with no vehicle stop after step 1: an empty road costs one small
inference and can never produce a plate. Close-up gate cameras where the
plate fills the view can use `detect_mode = "full_frame"` per camera (one
plate-detector pass over the whole frame, plus the vehicle model for the
vehicle's type and colour).

### Smaller detector input (416 or 480)

Each model's input size is read from its ONNX file, so a smaller export
needs only a new path in `[models]`. From the training weights:

```bash
yolo export model=path/to/best.pt format=onnx imgsz=416 dynamic=False simplify=True
```

Cost scales roughly with the square of the input: 416 is about 0.42x the work of
640, 480 about 0.56x. For the vehicle detector this is the right trade. For the
plate detector it matters in `full_frame` mode, where it sees the whole frame:
the catch is small plates: at 416 a 1920-px-wide frame is
shrunk about 4.6x, so a plate 100 px wide in the frame is only about 22 x 5 px at
the detector input, where small-object recall drops. With a smaller input, frame
the camera tighter (plates 150+ px wide), set an ROI, or keep 640. The detector
letterboxes only the camera's ROI (when one is set), so an ROI half the frame
wide doubles the plate's size at the detector input. Check the result on your
own footage before deploying.

### INT8 quantisation

Run `quantize_models.py` on a workstation (`pip install onnx onnxruntime
opencv-python numpy`) and copy the results to `/opt/anpr/models/`:

```bash
# detector: 200-500 frames from YOUR cameras (day + night), then check
# agreement with FP32 on different frames; the command fails if recall < 0.97
# (shown for the plate detector; the vehicle detector vehicle_dfine_n_416.onnx works the same way).
# Not tried yet with the D-FINE models: keep INT8 only if the check passes
python deploy/raspberry-pi/quantize_models.py detector \
  models/plate_dfine_n.onnx models/plate_dfine_n_int8.onnx --calib frames/calib
python deploy/raspberry-pi/quantize_models.py compare-detector \
  models/plate_dfine_n.onnx models/plate_dfine_n_int8.onnx --images frames/holdout

# OCR (only for the large transformer OCR; plate_ocr_lite is already small):
# dynamic INT8 of the MatMul/Gemm weights, then compare with FP32 on plate
# crops (labels file optional: "<file name><TAB><plate text>" per line)
python deploy/raspberry-pi/quantize_models.py ocr \
  models/anpr_ocr_nrtr.onnx models/anpr_ocr_nrtr_int8.onnx
python deploy/raspberry-pi/quantize_models.py compare-ocr \
  models/anpr_ocr_nrtr.onnx models/anpr_ocr_nrtr_int8.onnx \
  --images crops/ --labels crops/labels.tsv
```

Then point `[models] detector` / `ocr` at the INT8 files and restart.

What was checked while writing this guide (x86-64 desktop, Python
onnxruntime 1.24.4, CPU provider, 2 threads, the machine busy with other jobs;
**not** on a Pi; latencies are p50 and only comparable within a row; the plate
detector is the one used until 2026-12-22):

| Model | Result |
|---|---|
| `plate_yolo11n.onnx` (640), naive full-graph INT8 | **Unusable**: every confident score clipped to the same value (about 0.8) because the Detect head's logits were quantised with one range. This is why the tool keeps the head's final convolutions and post-processing in FP32. |
| same, `detector` command defaults (head final convs + post-processing FP32), 64 calibration frames | 87 ms -> 42 ms per frame; on 40 held-out frames: recall 1.000 / precision 0.972 vs FP32 detections, mean IoU 0.959. Size 10.6 MB -> 3.2 MB. |
| same, `--whole-head` | 87 ms -> 53 ms; recall 1.000 / precision 1.000, mean IoU 0.980. Size 4.5 MB. |
| `anpr_ocr_nrtr.onnx`, `ocr` command | 107 MB -> 69 MB (602 MatMul/Gemm quantised). On 60 labelled plate crops: same text as FP32 on 59 of 60 (0.983); exact-plate accuracy 0.850 for both FP32 and INT8; latency 4.6 s -> 3.1 s per read. |

This is agreement with the FP32 model on small samples, not a full accuracy
evaluation; run your normal evaluation set before you switch production units.
INT8 gains are largest on CPUs with the Armv8.2 dot-product instructions (the
Pi 5's Cortex-A76); the Pi 4's Cortex-A72 lacks them, so expect smaller gains
there. Pi timings: **TODO(measure)** with `anpr bench`.

**OCR cost:** the transformer OCR (`anpr_ocr_nrtr`) is by far the heaviest
model per call: on the busy desktop above one read took seconds, against tens
of milliseconds for the detector. Its cost on a Pi has not been measured
(**TODO(measure)**: `anpr bench --image <plate photo>` prints the OCR p50).
OCR runs only for plates that pass the gate, at most `max_ocr_per_track`
times per vehicle, so it limits vehicles per minute rather than frames per
second; if `anpr bench` shows more than about one second per read on your
board, use the INT8 OCR, lower `max_ocr_per_track` to 2, or use a smaller OCR
model that passes your accuracy check.

The `ocr` command used to rely on `quant_pre_process(skip_symbolic_shape=True)`;
with onnxruntime 1.24.4 that returns the un-optimised graph and nothing gets
quantised (the "INT8" file had the same size as the FP32 one). The tool now
folds the constant weights itself and refuses to write a model in which nothing
was quantised.

## 6. Cameras on a Pi

* Use the camera's **substream**, set in the camera's web UI to 1280x720 (or
  D1/704x576 with a tight field of view), **H.264**, 10-12 fps, constant
  bitrate 1-2 Mbps. Avoid H.265 "+", "smart codec" and ROI-encoding modes.
* The Pi 5 has **no H.264 hardware decoder** (only HEVC), so ffmpeg decodes in
  software. Decoding cost follows the camera's frame rate, not `stream.fps`
  (inter-coded frames must all be decoded), so lower the fps **in the camera**.
* **Pi 4 + H.264:** set `hwaccel = "v4l2m2m"` on the camera. The worker then
  probes the stream's codec and decodes with ffmpeg's `h264_v4l2m2m` (the
  SoC's hardware decoder); if that decoder fails to start, the camera falls
  back to software decoding by itself. The service user needs the `video`
  group (added by `install.sh`). Check that your ffmpeg has the decoder:
  `ffmpeg -hide_banner -decoders | grep v4l2m2m`. *(Hardware decoding on a
  Pi 4 has not been measured with this project; compare CPU use with and
  without it.)*
* **Pi 5:** leave `hwaccel` unset. Its HEVC decoder is a stateless V4L2 device
  that the `*_v4l2m2m` decoders do not drive (to our knowledge; not tested).
* Plates must still be large enough to read: about **100 px or more wide in the
  stream you decode** (see `docs/CAMERAS.md`). A 720p substream only works if
  the camera is framed tightly on the lane.
* Use the main stream only for a single camera on a Pi 5, and measure.

## 7. Heat, power, storage and time

* **Thermals.** The Pi throttles at about 80 °C and more severely at 85 °C.
  Sustained inference needs active cooling. Check:

  ```bash
  vcgencmd measure_temp
  vcgencmd get_throttled   # 0x0 = fine
  ```

  `get_throttled` bits: `0x1` under-voltage now, `0x2` ARM frequency capped
  now, `0x4` throttled now, `0x8` soft temperature limit now; `0x10000`,
  `0x20000`, `0x40000`, `0x80000` = the same conditions have occurred since boot.
  Any non-zero value in production needs a fix (power supply, cooling, airflow).
* **Outdoor enclosures.** A sealed box in direct sun can exceed 60 °C inside
  before the Pi adds any heat (common in Indian summers). Use a sun shield and
  ventilation, or keep the Pi indoors and run only the PoE camera outdoors.
* **Power.** Use the official PSU and a short cable. Under-voltage causes
  throttling and SD-card corruption. A small UPS (or PoE+ HAT on a UPS-backed
  switch) avoids database damage during power cuts.
* **Storage.** SQLite (WAL) and evidence JPEGs write continuously. Put
  `/var/lib/anpr` on an SSD: mount the SSD **at** `/var/lib/anpr` (the
  systemd unit only allows writes there). Keep `storage.max_evidence_gb` well
  below the free space.
* **Memory.** Keep some swap (zram or a swap file on the SSD) so a memory
  spike does not trigger the OOM killer; `setup.sh` warns when swap is below
  512 MB. Runtime memory with the default models: **TODO(measure)**.
* **Time.** Event timestamps come from the system clock and the Pi has no
  battery-backed clock by default (the Pi 5 RTC needs a battery). Make sure NTP
  works (`timedatectl` -> "System clock synchronized: yes") and let the service
  wait for it: `sudo systemctl enable systemd-time-wait-sync.service`.
* **CPU governor.** `ondemand` (default) is fine; `performance` gives steadier
  latency at the cost of heat.

## 8. Capacity planning

Measure on your own unit: `anpr bench --image plate.jpg --runs 50` (full
pipeline on one image), then watch `/metrics` and CPU temperature for an hour
with real cameras.

| Unit | Cameras | `stream.fps` | Detector | Measured latency / CPU |
|---|---|---|---|---|
| Pi 5 8 GB, Active Cooler | 1 | 4 | 416 INT8 | TODO(measure) |
| Pi 5 8 GB, Active Cooler | 2 | 3 | 416 INT8 | TODO(measure) |
| Pi 4 4 GB, fan | 1 | 2 | 416 INT8 | TODO(measure) |

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| ``version `GLIBC_2.xx' not found`` (or `GLIBCXX_3.4.xx`) from `anpr --version`, `setup.sh` or `install.sh` | The binary was built for a newer OS. Bundled ONNX Runtime: rebuild with `--features load-dynamic` in a Bookworm environment (section 4.B) and run `setup.sh --ort dynamic`, or move to a Trixie-based OS. `load-dynamic` binary: build it in the Pi's Debian release (or an older one). |
| `expected version >= '1.31.x'` | `ORT_DYLIB_PATH` points at an ONNX Runtime older than 1.31; install 1.31+. |
| `libonnxruntime.so: cannot open shared object file` | `load-dynamic` build without a library: check `ORT_DYLIB_PATH` in `/etc/anpr/anpr.env`. |
| `Exec format error` / `Illegal instruction` | Wrong architecture or a 32-bit OS; reinstall the 64-bit OS and use an `aarch64` binary. |
| Service restarts in a loop | `journalctl -u anpr -n 100`; then run the config check printed by `install.sh` (`anpr check` as the service user). |
| Camera stays `reconnecting` | Test the URL with `ffprobe -rtsp_transport tcp '<url>'` on the Pi; check credentials, substream path, network. |
| Frames late, CPU at 100 % | Lower the camera fps/resolution, enable motion and ROI, use the 416 INT8 detector, reduce `stream.fps`. |
| `get_throttled` not `0x0` | Power supply or cooling problem; see section 7. |
