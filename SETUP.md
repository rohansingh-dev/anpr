# Setup and evaluation for the backend team

The product is `anpr-rs/`: one Rust program with a REST API and a dashboard. The models are in this
repository, so a normal `git clone` is enough (no Git LFS, no Python for the server).

## 1. Build

Needs [Rust](https://rustup.rs) (on Windows also the Visual Studio C++ build tools) and an internet connection:
the build downloads ONNX Runtime. `ffmpeg` on the PATH is needed only for RTSP cameras and video files.

```bash
cd anpr-rs
cargo build --release --locked -p anpr-server                       # CPU, any system
# cargo build --release --locked -p anpr-server --features directml   # Windows GPU
# cargo build --release --locked -p anpr-server --features cuda       # NVIDIA, CUDA 12
cd ..
```

On Linux use a current distribution (Debian 13 or newer glibc); see `anpr-rs/docs/DEPLOYMENT.md`.

## 2. Start

`anpr.team.toml` holds the settings we use, without keys or cameras. Copy it, then start (from this folder):

```bash
cp anpr.team.toml anpr.toml
./anpr-rs/target/release/anpr check -c anpr.toml     # loads every model
./anpr-rs/target/release/anpr serve -c anpr.toml     # http://127.0.0.1:8090
```

On Windows, after the copy, you can double-click `run_project.bat` instead. Use this copy and not the file from
`init-config`: that one leaves out a few settings, such as the person filter.

The server listens on this machine only. For access from other machines set `host = "0.0.0.0"`, and put HTTPS in front.
The first start writes an admin key to `data/api_key.txt`. Keep it private.

## 3. Try the API

```bash
KEY=$(cat data/api_key.txt)
IMG=$(ls evaluation/close/images/*.jpg | head -1)
curl -H "X-API-Key: $KEY" -F image=@"$IMG" http://127.0.0.1:8090/v1/detect
```

- Dashboard: `http://127.0.0.1:8090/`; guide for API users: `/docs`
- Full reference: `anpr-rs/docs/API.md`; for VMS companies: `anpr-rs/docs/VMS_API.md`, programs in `anpr-rs/docs/samples/`

Use a number only when `read_status` is `read` (single pictures) or `plate_status` is `confirmed` (live).

## 4. Measure how good it is

`evaluation/` has labelled pictures that the models were not trained on. See `evaluation/README.md` for the command,
the result we get and what it does and does not show. To test on your own cameras, send your own pictures to `/v1/detect`:
that tells you more than any number here.

## 5. Tests

```bash
cd anpr-rs && cargo test --workspace --locked
```

## Not in this repository

Training data, field-camera pictures, base weights, old versions (`_archive/`), and the optional large OCR
`anpr_ocr_nrtr.onnx` (over GitHub's 100 MB file limit; the default settings do not use it). `README.md` mentions some of
these. The training scripts are here to read; they do not run without the data.

The Raspberry Pi models are missing on purpose: the old ones are AGPL-3.0 (Ultralytics) and new ones are not trained yet.

Licences: read `LICENCES.md` before commercial use. Changes per version: `CHANGELOG.md`.
