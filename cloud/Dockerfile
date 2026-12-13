# Multi-stage portable build for betahelixbuilder with embedded Tier 2 dASPR C++ FFI.
# Note: dun2010_mirror.bin is NOT bundled; mount or pass via --rotlib / DASPR_ROTLIB at runtime.

FROM rust:1.86-bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    make \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .
RUN cargo build --release --locked 2>/dev/null || cargo build --release

FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libstdc++6 \
    python3 \
    python3-matplotlib \
    python3-numpy \
    python3-pandas \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /src/target/release/betahelixbuilder /usr/local/bin/betahelixbuilder
COPY scripts/ /app/scripts/

ENV DASPR_ROTLIB=/data/dun2010_mirror.bin
ENTRYPOINT ["betahelixbuilder"]
