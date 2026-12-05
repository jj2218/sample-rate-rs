#!/usr/bin/env bash
# Fetch libsamplerate 0.2.2 (Secret Rabbit Code, BSD-2, © Erik de Castro Lopo) into the gitignored
# .cache/libsamplerate/: the sample-rate port's C oracle (built strict: crates/libsamplerate-sys)
# and its speed baseline (the Debian-flags and x86-64-v3 copies). SHA-256 pinned. Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."

URL=https://github.com/libsndfile/libsamplerate/releases/download/0.2.2/libsamplerate-0.2.2.tar.xz
SHA=3258da280511d24b49d6b08615bbe824d0cacc9842b0e4caf11c52cf2b043893
DIR=.cache/libsamplerate

source scripts/fetch.sh
fetch "$URL" "$SHA" "$DIR/libsamplerate-0.2.2.tar.xz"
if [ ! -f "$DIR/.unpacked" ]; then
  rm -rf "$DIR/libsamplerate-0.2.2"
  tar xJf "$DIR/libsamplerate-0.2.2.tar.xz" -C "$DIR"
  touch "$DIR/.unpacked"
fi
echo "libsamplerate: ok ($DIR/libsamplerate-0.2.2; sha256 verified)"
