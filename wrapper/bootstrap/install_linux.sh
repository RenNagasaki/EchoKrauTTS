#!/usr/bin/env bash
# Optional Linux starter for the F5-TTS wrapper (SPEC §3).
# Used only when no Python is available to run bootstrap.py directly: it fetches
# uv, then runs bootstrap.py via uv's managed Python.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
# Same pin as UV_VERSION/UV_ASSETS in bootstrap.py (uv >= 0.14 refuses AMD's ROCm wheels).
UV_VERSION="0.13.17"
UV_SHA256="aed32e5d7f83da8d91dc5cd266791282eb2c4d0393ae825d26786d1cf72ac55c"
UV_DIR="$ROOT/.uv/$UV_VERSION"
UV="$UV_DIR/uv"

if [ ! -x "$UV" ]; then
    mkdir -p "$UV_DIR"
    TMP="$(mktemp -d "$ROOT/.uv/tmp-XXXXXX")"
    trap 'rm -rf "$TMP"' EXIT
    FOUND=""
    if command -v uv >/dev/null 2>&1; then
        cp "$(command -v uv)" "$TMP/uv" 2>/dev/null || true
        FOUND="$("$TMP/uv" --version 2>/dev/null || true)"
    fi
    if [ "$(echo "$FOUND" | cut -d' ' -f2)" != "$UV_VERSION" ]; then
        ASSET="uv-x86_64-unknown-linux-gnu.tar.gz"
        URL="https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$ASSET"
        curl -fL "$URL" -o "$TMP/$ASSET"
        HASH="$(sha256sum "$TMP/$ASSET" | cut -d' ' -f1)"
        if [ "$HASH" != "$UV_SHA256" ]; then
            echo "Checksum mismatch for $URL: expected $UV_SHA256, got $HASH" >&2
            exit 1
        fi
        rm -f "$TMP/uv"
        mkdir "$TMP/extracted"
        tar -xzf "$TMP/$ASSET" -C "$TMP/extracted"
        mv "$(find "$TMP/extracted" -name uv -type f | head -n 1)" "$TMP/uv"
    fi
    chmod +x "$TMP/uv"
    mv -f "$TMP/uv" "$UV"
    rm -rf "$TMP"
    trap - EXIT
fi

# --no-project is REQUIRED: cwd may be the wrapper dir (which has a pyproject.toml).
# Without it, `uv run` treats that as a project and auto-syncs `.venv` from
# pyproject (f5-tts → torch 2.12+cpu + torchcodec) *before* bootstrap.py runs,
# clobbering the pinned torch (2.7.0+cu128, no torchcodec) step_deps installs.
exec "$UV" run --no-project --python 3.11 python "$SCRIPT_DIR/bootstrap.py" "$@"
