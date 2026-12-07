"""Process-stable string hashing.

Python's built-in ``hash(str)`` is salted per process unless PYTHONHASHSEED is
set, so using it to derive RNG seeds or identifiers makes runs irreproducible.
Use :func:`stable_hash` instead wherever a deterministic integer is needed.
"""

from __future__ import annotations

import zlib


def stable_hash(text: str, modulo: int | None = None) -> int:
    """Return a non-negative CRC32 of ``text`` that is identical across processes."""
    value = zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF
    return value % modulo if modulo else value
