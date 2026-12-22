#!/usr/bin/env python3
"""Entrypoint for 'Corgi Astronaut Slurping Ramen in Zero Gravity'.

Validates entry.png beside this file (PNG signature, IHDR 1024x1024, chunk walk
ending in IEND, size <= 1 MiB) and copies it to /output/entry.png (or
$MAKEFUN_OUTPUT_DIR/entry.png). Pure Python stdlib; no network access.
"""

from __future__ import annotations

import os
import shutil
import struct
import sys

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
EXPECTED_WIDTH = 1024
EXPECTED_HEIGHT = 1024
MAX_BYTES = 1_048_576  # 1 MiB


def validate_png(path: str) -> int:
    if not os.path.isfile(path):
        raise ValueError(f"Asset not found or not a regular file: {path}")

    size = os.path.getsize(path)
    if size <= 0:
        raise ValueError(f"Asset is empty: {path}")
    if size > MAX_BYTES:
        raise ValueError(f"Asset exceeds {MAX_BYTES} bytes (got {size} bytes): {path}")

    with open(path, "rb") as f:
        data = f.read()

    if len(data) != size:
        raise ValueError(f"Short read on asset: expected {size} bytes, got {len(data)}")

    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f"Invalid PNG signature in {path}")

    pos = len(PNG_SIGNATURE)
    if pos + 8 > len(data):
        raise ValueError("Truncated PNG: missing IHDR header")

    ihdr_len, ihdr_type = struct.unpack(">I4s", data[pos : pos + 8])
    if ihdr_type != b"IHDR" or ihdr_len != 13:
        raise ValueError(f"Invalid first chunk: expected 13-byte IHDR, got {ihdr_type!r} ({ihdr_len} bytes)")
    if pos + 12 + ihdr_len > len(data):
        raise ValueError("Truncated PNG: incomplete IHDR chunk")

    width, height = struct.unpack(">II", data[pos + 8 : pos + 16])
    if width != EXPECTED_WIDTH or height != EXPECTED_HEIGHT:
        raise ValueError(f"Invalid dimensions: expected {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}, got {width}x{height}")

    # Walk PNG chunks to verify complete file ending with valid 0-byte IEND trailer.
    seen_iend = False
    while pos < len(data):
        if pos + 8 > len(data):
            raise ValueError(f"Truncated PNG chunk header at offset {pos}")
        chunk_len, chunk_type = struct.unpack(">I4s", data[pos : pos + 8])
        chunk_end = pos + 12 + chunk_len
        if chunk_end > len(data):
            raise ValueError(f"Truncated PNG chunk {chunk_type!r} at offset {pos}")
        pos = chunk_end
        if chunk_type == b"IEND":
            if chunk_len != 0:
                raise ValueError(f"Invalid IEND chunk length: expected 0, got {chunk_len}")
            seen_iend = True
            break

    if not seen_iend:
        raise ValueError("Invalid PNG: missing IEND trailer")
    if pos != len(data):
        raise ValueError(f"Invalid PNG: {len(data) - pos} trailing bytes after IEND")

    return size


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "entry.png")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    dst = os.path.join(out_dir, "entry.png")

    try:
        size = validate_png(src)
        os.makedirs(out_dir, exist_ok=True)
        shutil.copyfile(src, dst)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"OK: validated {EXPECTED_WIDTH}x{EXPECTED_HEIGHT} PNG ({size:,} bytes) -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
