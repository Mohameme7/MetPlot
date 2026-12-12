"""64-bit GRIB1/GRIB2 message reader and cfgrib Windows >2 GiB offset/leak fix.

On Windows, C ``long`` is 32-bit signed (max 2,147,483,647 bytes = 2 GiB).
ecCodes' ``codes_get_long(h, "offset")`` and ``FILE*``/``fseek`` calls overflow
past 2 GiB, causing cfgrib to record every message beyond 2 GiB as a duplicate
multi-field offset ``(0, N)``. Reading such an entry then seeks to byte 0 and
loops ``N`` times calling ``codes_grib_new_from_file`` without releasing the
intermediate C handles, leaking gigabytes of unmanaged memory and returning the
wrong timestep.

This module reads GRIB message slices via Python's 64-bit ``seek``/``read`` and
decodes them directly with ``eccodes.codes_new_from_message``, eliminating both
the 2 GiB ceiling and the multi-field handle leak.
"""

from __future__ import annotations

import logging
import os
import struct
import tempfile
from typing import Any, BinaryIO, Iterator

logger = logging.getLogger(__name__)

_LARGE_FILE_THRESHOLD = 2_000_000_000
_PATCHED = False


def read_grib_message_bytes(
    fh: BinaryIO,
    offset: int,
    file_size: int | None = None,
) -> tuple[int, bytes] | None:
    """Read one complete GRIB1 or GRIB2 message starting at or after a 64-bit offset."""
    if file_size is None:
        cur = fh.tell()
        fh.seek(0, os.SEEK_END)
        file_size = fh.tell()
        fh.seek(cur)

    pos = int(offset)
    if pos < 0 or pos + 16 > file_size:
        return None

    fh.seek(pos)
    hdr = fh.read(16)
    if len(hdr) < 16:
        return None

    if hdr[:4] != b"GRIB":
        chunk_size = 65536
        search_pos = pos
        found = -1
        while search_pos < file_size:
            fh.seek(search_pos)
            buf = fh.read(chunk_size)
            if not buf:
                break
            idx = buf.find(b"GRIB")
            if idx != -1:
                found = search_pos + idx
                break
            if len(buf) < chunk_size:
                break
            search_pos += chunk_size - 3
        if found < 0 or found + 16 > file_size:
            return None
        pos = found
        fh.seek(pos)
        hdr = fh.read(16)
        if len(hdr) < 16 or hdr[:4] != b"GRIB":
            return None

    edition = hdr[7]
    if edition == 2:
        msg_len = struct.unpack(">Q", hdr[8:16])[0]
    elif edition == 1:
        msg_len = (hdr[4] << 16) | (hdr[5] << 8) | hdr[6]
    else:
        return None

    if msg_len < 16 or pos + msg_len > file_size:
        return None

    rest = fh.read(msg_len - 16)
    if len(rest) != msg_len - 16:
        return None
    return pos, hdr + rest


def has_grib2_multifield(raw_msg: bytes) -> bool:
    """Return True if a GRIB2 message contains more than one Section 7 (multi-field)."""
    n = len(raw_msg)
    if n < 24 or raw_msg[:4] != b"GRIB" or raw_msg[7] != 2:
        return False

    pos = 16
    sec7_count = 0
    while pos + 5 <= n:
        if raw_msg[pos : pos + 4] == b"7777":
            break
        sec_len = struct.unpack(">I", raw_msg[pos : pos + 4])[0]
        if sec_len < 5 or pos + sec_len > n:
            break
        if raw_msg[pos + 4] == 7:
            sec7_count += 1
            if sec7_count > 1:
                return True
        pos += sec_len
    return False


def _decode_multifield_handle(raw_msg: bytes, field_index: int) -> int:
    """Decode the N-th sub-field from a single multi-field GRIB2 message without leaking handles."""
    import eccodes
    from cfgrib.messages import multi_enabled

    with tempfile.TemporaryFile() as tf:
        tf.write(raw_msg)
        tf.seek(0)
        codes_id = None
        with multi_enabled(tf):
            for _ in range(field_index + 1):
                prev_id = codes_id
                codes_id = eccodes.codes_grib_new_from_file(tf)
                if prev_id is not None:
                    eccodes.codes_release(prev_id)
                if codes_id is None:
                    raise EOFError(f"Multi-field index {field_index} out of range")
        return codes_id


def _iter_multifield_handles(raw_msg: bytes) -> Iterator[int]:
    """Yield every ecCodes handle inside a single multi-field GRIB2 message."""
    import eccodes
    from cfgrib.messages import multi_enabled

    with tempfile.TemporaryFile() as tf:
        tf.write(raw_msg)
        tf.seek(0)
        with multi_enabled(tf):
            while True:
                codes_id = eccodes.codes_grib_new_from_file(tf)
                if codes_id is None:
                    break
                yield codes_id


def decode_message_at_offset(
    fh: BinaryIO,
    offset: int | tuple[int, int],
    file_size: int | None = None,
) -> int:
    """Decode one ecCodes handle at an arbitrary 64-bit byte offset (or (offset, field_idx))."""
    import eccodes

    if isinstance(offset, tuple):
        byte_off, field_idx = int(offset[0]), int(offset[1])
    else:
        byte_off, field_idx = int(offset), 0

    res = read_grib_message_bytes(fh, byte_off, file_size=file_size)
    if res is None:
        raise EOFError(f"End of file at offset {byte_off}")
    _, raw_msg = res

    if field_idx == 0 and not has_grib2_multifield(raw_msg):
        return eccodes.codes_new_from_message(raw_msg)
    return _decode_multifield_handle(raw_msg, field_idx)


def patch_cfgrib_64bit_offsets() -> None:
    """Monkey-patch cfgrib's FileStreamItems and Message.from_file for >2 GiB 64-bit safety."""
    global _PATCHED
    if _PATCHED:
        return

    import cfgrib.messages as cm
    import eccodes

    orig_from_file = cm.Message.from_file.__func__
    orig_items_iter = cm.FileStreamItems.__iter__

    @classmethod  # type: ignore[misc]
    def _patched_from_file(cls: Any, file: BinaryIO, offset: Any = None, **kwargs: Any) -> Any:
        if offset is None:
            return orig_from_file(cls, file, offset=None, **kwargs)
        codes_id = decode_message_at_offset(file, offset)
        return cls(codes_id=codes_id, **kwargs)

    def _patched_items_iter(self: Any) -> Iterator[tuple[int | tuple[int, int], Any]]:
        path = self.filestream.path
        try:
            file_size = os.path.getsize(path)
        except OSError:
            file_size = 0

        if file_size < _LARGE_FILE_THRESHOLD:
            yield from orig_items_iter(self)
            return

        errors = self.filestream.errors
        valid_found = False
        with open(path, "rb") as fh:
            pos = 0
            while pos + 16 <= file_size:
                res = read_grib_message_bytes(fh, pos, file_size=file_size)
                if res is None:
                    break
                msg_off, raw_msg = res
                pos = msg_off + len(raw_msg)
                try:
                    if has_grib2_multifield(raw_msg):
                        for sub_idx, gid in enumerate(_iter_multifield_handles(raw_msg)):
                            valid_found = True
                            key: int | tuple[int, int] = msg_off if sub_idx == 0 else (msg_off, sub_idx)
                            yield (key, cm.Message(codes_id=gid, errors=errors))
                    else:
                        gid = eccodes.codes_new_from_message(raw_msg)
                        valid_found = True
                        yield (msg_off, cm.Message(codes_id=gid, errors=errors))
                except Exception:
                    if errors == "ignore":
                        pass
                    elif errors == "raise":
                        raise
                    else:
                        logger.exception("Skipping corrupted GRIB message at offset %d", msg_off)

        if not valid_found:
            raise EOFError(f"No valid message found: {path!r}")

    cm.Message.from_file = _patched_from_file
    cm.FileStreamItems.__iter__ = _patched_items_iter
    _PATCHED = True
