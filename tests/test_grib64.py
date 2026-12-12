"""Unit tests for 64-bit GRIB1/GRIB2 message parsing and cfgrib >2 GiB patch."""

from __future__ import annotations

import io
import struct

from MetPlot.utils.grib64 import (
    has_grib2_multifield,
    patch_cfgrib_64bit_offsets,
    read_grib_message_bytes,
)


def _make_grib2(sections: list[tuple[int, bytes]]) -> bytes:
    body = b""
    for sec_num, payload in sections:
        sec_len = 5 + len(payload)
        body += struct.pack(">IB", sec_len, sec_num) + payload
    total_len = 16 + len(body) + 4
    header = b"GRIB" + b"\x00\x00\x00" + bytes([2]) + struct.pack(">Q", total_len)
    return header + body + b"7777"


def _make_grib1(payload: bytes) -> bytes:
    total_len = 8 + len(payload) + 4
    length_bytes = bytes([(total_len >> 16) & 0xFF, (total_len >> 8) & 0xFF, total_len & 0xFF])
    return b"GRIB" + length_bytes + bytes([1]) + payload + b"7777"


def test_read_grib2_single_and_chained():
    m1 = _make_grib2([(1, b"abc"), (7, b"1234")])
    m2 = _make_grib2([(1, b"xyz"), (7, b"567890")])
    buf = io.BytesIO(m1 + m2)

    off1, raw1 = read_grib_message_bytes(buf, 0)
    assert off1 == 0
    assert raw1 == m1

    off2, raw2 = read_grib_message_bytes(buf, len(m1))
    assert off2 == len(m1)
    assert raw2 == m2

    assert read_grib_message_bytes(buf, len(m1) + len(m2)) is None


def test_read_grib2_with_leading_padding():
    m1 = _make_grib2([(7, b"hello")])
    buf = io.BytesIO(b"\x00\x01\x02JUNK" + m1)

    off, raw = read_grib_message_bytes(buf, 0)
    assert off == 7
    assert raw == m1


def test_read_grib1_message():
    m1 = _make_grib1(b"abcdefghij")
    buf = io.BytesIO(m1)

    off, raw = read_grib_message_bytes(buf, 0)
    assert off == 0
    assert raw == m1


def test_has_grib2_multifield():
    single = _make_grib2([(1, b"a"), (4, b"b"), (7, b"c")])
    multi = _make_grib2([(1, b"a"), (4, b"b"), (7, b"c"), (4, b"d"), (7, b"e")])
    grib1 = _make_grib1(b"abcdefghij")

    assert has_grib2_multifield(single) is False
    assert has_grib2_multifield(multi) is True
    assert has_grib2_multifield(grib1) is False


def test_patch_cfgrib_64bit_offsets_idempotent():
    patch_cfgrib_64bit_offsets()
    patch_cfgrib_64bit_offsets()
