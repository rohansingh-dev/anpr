# syntax=docker/dockerfile:1.7
#
# ANPR service image - multi-stage, multi-arch (linux/amd64, linux/arm64).
#
# Build from the workspace root (anpr-rs/), not from this directory:
#   docker build -f deploy/docker/Dockerfile -t anpr:1.0.0 .
# Multi-arch (cross-compiles on the build host; no slow QEMU emulation of rustc):
#   docker buildx build --platform linux/amd64,linux/arm64 \
#       -f deploy/docker/Dockerfile -t registry.example.com/anpr:1.0.0 --push .
# Export only the binary (e.g. for a Raspberry Pi):
#   docker buildx build --platform linux/arm64 -f deploy/docker/Dockerfile \
#       --target export --output type=local,dest=dist/linux-arm64 .
#
# Build args:
#   RUST_VERSION     rust image tag prefix (default 1 = latest stable 1.x; pin e.g. 1.100)
#   DEBIAN_RELEASE   trixie (default) or bookworm. The default build links the
#                    prebuilt ONNX Runtime that `ort` downloads; it needs a
#                    current glibc/libstdc++ (Debian 13). With bookworm, also set
#                    CARGO_FEATURES=load-dynamic.
#   CARGO_FEATURES   extra anpr-server features, comma-separated (e.g. load-dynamic)
#   ORT_VERSION      load-dynamic only: Microsoft ONNX Runtime release put into
#                    the image (default 1.31.1, minimum 1.31.0). Its SHA-256 is
#                    built in for 1.31.0, 1.31.1 and 1.32.0 (x64 + aarch64);
#   ORT_SHA256       for other versions pass the tarball's SHA-256 (single-arch
#                    builds only). The download is refused when it does not match.
#
# With load-dynamic the image contains /opt/anpr/lib/libonnxruntime.so and sets
# ORT_DYLIB_PATH to it. The default build ignores ORT_DYLIB_PATH.
#
# Runtime: models are mounted at /models, data (SQLite + evidence) at /data,
# config at /etc/anpr/anpr.toml (a default for containers is baked in).

ARG RUST_VERSION=1
ARG DEBIAN_RELEASE=trixie

# ----------------------------------------------------------------------------
FROM --platform=$BUILDPLATFORM rust:${RUST_VERSION}-${DEBIAN_RELEASE} AS builder
ARG TARGETARCH
ARG BUILDARCH
ARG CARGO_FEATURES=""
ARG ORT_VERSION=1.31.1
ARG ORT_SHA256=""

# Host tools + a cross toolchain when the target architecture differs.
# libssl-dev/pkg-config: the ort build script downloads ONNX Runtime over TLS.
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends pkg-config libssl-dev ca-certificates curl; \
    if [ "$TARGETARCH" != "$BUILDARCH" ]; then \
        apt-get install -y --no-install-recommends "crossbuild-essential-${TARGETARCH}"; \
    fi; \
    rm -rf /var/lib/apt/lists/*; \
    case "$TARGETARCH" in \
        amd64) echo x86_64-unknown-linux-gnu > /rust-target ;; \
        arm64) echo aarch64-unknown-linux-gnu > /rust-target ;; \
        *) echo "unsupported TARGETARCH: $TARGETARCH" >&2; exit 1 ;; \
    esac; \
    rustup target add "$(cat /rust-target)"

# load-dynamic builds: Microsoft's ONNX Runtime release for the target
# architecture, checked against its SHA-256 (values from the GitHub release
# metadata of microsoft/onnxruntime). /out/ort stays empty for default builds.
RUN set -eu; \
    mkdir -p /out/ort; \
    case ",$(printf '%s' "$CARGO_FEATURES" | tr ' ' ',')," in \
        *,load-dynamic,*|*,anpr-server/load-dynamic,*|*,anpr-core/load-dynamic,*) ;; \
        *) echo "ONNX Runtime is linked into the binary: nothing to download"; exit 0 ;; \
    esac; \
    case "$TARGETARCH" in amd64) ort_arch=x64 ;; arm64) ort_arch=aarch64 ;; *) exit 1 ;; esac; \
    lowest="$(printf '%s\n%s\n' 1.31.0 "$ORT_VERSION" | sort -V | head -n1)"; \
    if [ "$lowest" != "1.31.0" ]; then \
        echo "ORT_VERSION $ORT_VERSION is older than 1.31.0, which this build of ort requires" >&2; exit 1; \
    fi; \
    case "${ORT_VERSION}-${ort_arch}" in \
        1.31.0-x64)     known=cc5c72baf5ae5c8238a6841f0897227be2d02826b9cf98eaf02fdefaeeb03a57 ;; \
        1.31.0-aarch64) known=c5b8b3cca31f3d643a3b313b8f42e2d0f16a4fcefd02cda343d97bd5306afaab ;; \
        1.31.1-x64)     known=c849e36a1ef3e22d4ff217b9d1ce4a3cf5b9467b975610913ae959ad5b16bdc9 ;; \
        1.31.1-aarch64) known=5317505e2da99be65f8e2775ba3c2afd6d2961fd78aba1bd8f56159f48820c78 ;; \
        1.32.0-x64)     known=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503 ;; \
        1.32.0-aarch64) known=81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939 ;; \
        *) known="" ;; \
    esac; \
    expected="${ORT_SHA256:-$known}"; \
    if [ -z "$expected" ]; then \
        echo "no SHA-256 known for ONNX Runtime $ORT_VERSION ($ort_arch): pass --build-arg ORT_SHA256=<hex>" >&2; exit 1; \
    fi; \
    name="onnxruntime-linux-${ort_arch}-${ORT_VERSION}"; \
    curl -fsSL --retry 3 --proto '=https' --tlsv1.2 -o /tmp/ort.tgz \
        "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${name}.tgz"; \
    echo "${expected}  /tmp/ort.tgz" | sha256sum -c -; \
    mkdir -p /tmp/ort; \
    tar -xzf /tmp/ort.tgz -C /tmp/ort --no-same-owner; \
    cp -a "/tmp/ort/${name}/lib/." /out/ort/; \
    rm -rf /out/ort/pkgconfig /out/ort/cmake /tmp/ort /tmp/ort.tgz; \
    test -e /out/ort/libonnxruntime.so; \
    ls -l /out/ort

# Linkers / C and C++ compilers per target (the triplet-prefixed names also
# exist for the native architecture on Debian, so these are safe either way).
ENV CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
    CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc \
    CXX_aarch64_unknown_linux_gnu=aarch64-linux-gnu-g++ \
    AR_aarch64_unknown_linux_gnu=aarch64-linux-gnu-ar \
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=x86_64-linux-gnu-gcc \
    CC_x86_64_unknown_linux_gnu=x86_64-linux-gnu-gcc \
    CXX_x86_64_unknown_linux_gnu=x86_64-linux-gnu-g++ \
    AR_x86_64_unknown_linux_gnu=x86_64-linux-gnu-ar \
    CARGO_TERM_COLOR=never

WORKDIR /src
COPY . .

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/root/.cache/ort.pyke.io \
    --mount=type=cache,target=/src/target,id=anpr-target-${TARGETARCH} \
    set -eux; \
    target="$(cat /rust-target)"; \
    cargo build --release --locked -p anpr-server --target "$target" \
        ${CARGO_FEATURES:+--features "$CARGO_FEATURES"}; \
    install -D -m 0755 "target/$target/release/anpr" /out/anpr; \
    /out/anpr --version || true

# ----------------------------------------------------------------------------
# `--target export --output type=local,dest=DIR` writes just the binary.
FROM scratch AS export
COPY --from=builder /out/anpr /anpr

# ----------------------------------------------------------------------------
FROM debian:${DEBIAN_RELEASE}-slim AS runtime

ARG ANPR_UID=10001
ARG ANPR_GID=10001

# ffmpeg/ffprobe: camera ingestion. curl: HEALTHCHECK. tini: PID 1 that
# forwards signals and reaps ffmpeg children. sqlite3: online DB backups.
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends ffmpeg ca-certificates curl tini sqlite3; \
    rm -rf /var/lib/apt/lists/*; \
    groupadd --system --gid "$ANPR_GID" anpr; \
    useradd --system --uid "$ANPR_UID" --gid anpr --home-dir /data --no-create-home \
            --shell /usr/sbin/nologin anpr; \
    install -d -m 0750 -o anpr -g anpr /data; \
    install -d -m 0755 /models /etc/anpr /opt/anpr/lib

COPY --from=builder /out/anpr /usr/local/bin/anpr
COPY --from=builder /out/ort/ /opt/anpr/lib/
COPY deploy/docker/anpr.toml /etc/anpr/anpr.toml

# Fail the build (instead of the container) when the binary cannot run on this
# base image, e.g. a glibc/libstdc++ that is too old for it.
RUN /usr/local/bin/anpr --version

LABEL org.opencontainers.image.title="anpr" \
      org.opencontainers.image.description="ANPR service: Indian number-plate recognition API, live RTSP cameras, events, webhooks" \
      org.opencontainers.image.licenses="LicenseRef-Proprietary"

# Change the port with ANPR_SERVER_PORT (it also drives the HEALTHCHECK below).
# NO_COLOR: plain log lines for `docker logs` / log drivers (no ANSI colours).
# ORT_DYLIB_PATH: read only by load-dynamic builds (the library is in the image
# then); the default build ignores it.
ENV ANPR_LOG=info \
    NO_COLOR=1 \
    ORT_DYLIB_PATH=/opt/anpr/lib/libonnxruntime.so

USER anpr:anpr
WORKDIR /data
VOLUME ["/data", "/models"]
EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl -fsS --max-time 4 "http://127.0.0.1:${ANPR_SERVER_PORT:-8090}/v1/health" > /dev/null || exit 1

STOPSIGNAL SIGTERM
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/anpr"]
CMD ["serve", "-c", "/etc/anpr/anpr.toml"]
