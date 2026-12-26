"""Direct GIL-free GRIB2 Section 5/6/7 fast-path decoder for WebGL frame streaming.

Bypasses ecCodes handle allocation and float64 array conversion for the three
dominant NWP GRIB2 packing templates:
  - Template 5.42 (CCSDS / AEC): ECMWF IFS, AIFS, ICON (via bundled libaec)
  - Template 5.40 (JPEG2000): GFS, HRRR, GEM, GEPS (via bundled OpenJPEG)
  - Template 5.0  (Simple Packing): pure NumPy bit-unpacking

For >1 MPx WebGL textures (uint16), quantized GRIB integers (<=16 bits) are
oriented, strided/cropped, and mapped directly to uint16 via a small L1-resident
LUT without ever materializing float64 or float32 arrays. Any unsupported
template, scan mode, multi-field message, or missing native library returns
None so callers fall back transparently to ecCodes.
"""

from __future__ import annotations

import ctypes
import glob
import logging
import os
import struct
import sys
import threading
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_AEC_DATA_MSB = 4
_OPJ_CODEC_J2K = 0
_OPJ_STREAM_CHUNK = 1024 * 1024
_NAN_SENTINEL_F32 = np.float32(-9.99e30)
_MISSING_U16 = np.uint16(65535)

_LIB_LOCK = threading.Lock()
_AEC_LIB: Any = None
_AEC_PROBED = False
_OPJ_LIB: Any = None
_OPJ_PROBED = False


class _AecStream(ctypes.Structure):
    """C ABI layout for libaec's struct aec_stream."""

    _fields_ = [
        ("next_in", ctypes.c_void_p),
        ("avail_in", ctypes.c_size_t),
        ("total_in", ctypes.c_size_t),
        ("next_out", ctypes.c_void_p),
        ("avail_out", ctypes.c_size_t),
        ("total_out", ctypes.c_size_t),
        ("bits_per_sample", ctypes.c_uint),
        ("block_size", ctypes.c_uint),
        ("rsi", ctypes.c_uint),
        ("flags", ctypes.c_uint),
        ("state", ctypes.c_void_p),
    ]


class _OpjImageComp(ctypes.Structure):
    """C ABI layout for OpenJPEG 2.x opj_image_comp_t."""

    _fields_ = [
        ("dx", ctypes.c_uint32),
        ("dy", ctypes.c_uint32),
        ("w", ctypes.c_uint32),
        ("h", ctypes.c_uint32),
        ("x0", ctypes.c_int32),
        ("y0", ctypes.c_int32),
        ("prec", ctypes.c_uint32),
        ("bpp", ctypes.c_uint32),
        ("sgnd", ctypes.c_uint32),
        ("resno_decoded", ctypes.c_uint32),
        ("factor", ctypes.c_uint32),
        ("data", ctypes.POINTER(ctypes.c_int32)),
        ("alpha", ctypes.c_uint16),
    ]


class _OpjImage(ctypes.Structure):
    """C ABI prefix layout for OpenJPEG 2.x opj_image_t."""

    _fields_ = [
        ("x0", ctypes.c_uint32),
        ("y0", ctypes.c_uint32),
        ("x1", ctypes.c_uint32),
        ("y1", ctypes.c_uint32),
        ("numcomps", ctypes.c_uint32),
        ("color_space", ctypes.c_int32),
        ("comps", ctypes.POINTER(_OpjImageComp)),
    ]


_OPJ_READ_FN = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
_OPJ_SKIP_FN = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p)
_OPJ_SEEK_FN = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p)


class _MemStreamState:
    """In-memory buffer cursor backing an OpenJPEG stream callback."""

    __slots__ = ("buf", "size", "pos")

    def __init__(self, buf: bytes | memoryview) -> None:
        self.buf = buf
        self.size = len(buf)
        self.pos = 0


def _candidate_lib_dirs() -> list[str]:
    """Return directories likely to contain ecCodes' bundled native libraries."""
    dirs: list[str] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass and os.path.isdir(meipass):
        dirs.append(meipass)
    try:
        import eccodes

        ecc_dir = os.path.dirname(os.path.abspath(eccodes.__file__))
        if os.path.isdir(ecc_dir):
            dirs.append(ecc_dir)
    except Exception:
        pass
    for sub in (
        os.path.join(sys.prefix, "Library", "bin"),
        os.path.join(sys.prefix, "lib"),
        os.path.join(sys.prefix, "Lib", "site-packages", "eccodes"),
    ):
        if os.path.isdir(sub) and sub not in dirs:
            dirs.append(sub)
    return dirs


def _find_native_lib(patterns: tuple[str, ...]) -> str | None:
    """Locate a shared library matching patterns in known ecCodes/runtime directories."""
    for base in _candidate_lib_dirs():
        for pat in patterns:
            matches = glob.glob(os.path.join(base, pat))
            if matches:
                return matches[0]
            matches = glob.glob(os.path.join(base, "**", pat), recursive=True)
            if matches:
                return matches[0]
    return None


def _load_aec_lib() -> Any:
    """Lazily load libaec (aec.dll / libaec.so / libaec.dylib) once."""
    global _AEC_LIB, _AEC_PROBED
    if _AEC_PROBED:
        return _AEC_LIB
    with _LIB_LOCK:
        if _AEC_PROBED:
            return _AEC_LIB
        _AEC_PROBED = True
        patterns = ("aec.dll", "*aec*.dll") if os.name == "nt" else ("libaec.so*", "libaec*.dylib")
        lib_path = _find_native_lib(patterns)
        candidates = [lib_path] if lib_path else []
        if os.name != "nt":
            candidates.extend(["libaec.so.0", "libaec.so", "libaec.dylib"])
        for cand in candidates:
            if not cand:
                continue
            try:
                lib = ctypes.CDLL(cand)
                lib.aec_buffer_decode.argtypes = [ctypes.POINTER(_AecStream)]
                lib.aec_buffer_decode.restype = ctypes.c_int
                _AEC_LIB = lib
                logger.info("Loaded direct libaec fast decoder from %s", cand)
                break
            except Exception as exc:
                logger.debug("Could not load libaec from %s: %s", cand, exc)
        return _AEC_LIB


def _load_openjp2_lib() -> Any:
    """Lazily load OpenJPEG 2.x (openjp2.dll / libopenjp2.so / libopenjp2.dylib) once."""
    global _OPJ_LIB, _OPJ_PROBED
    if _OPJ_PROBED:
        return _OPJ_LIB
    with _LIB_LOCK:
        if _OPJ_PROBED:
            return _OPJ_LIB
        _OPJ_PROBED = True
        patterns = ("openjp2.dll", "*openjp2*.dll") if os.name == "nt" else ("libopenjp2.so*", "libopenjp2*.dylib")
        lib_path = _find_native_lib(patterns)
        candidates = [lib_path] if lib_path else []
        if os.name != "nt":
            candidates.extend(["libopenjp2.so.7", "libopenjp2.so", "libopenjp2.dylib"])
        for cand in candidates:
            if not cand:
                continue
            try:
                lib = ctypes.CDLL(cand)
                lib.opj_version.restype = ctypes.c_char_p
                ver = lib.opj_version().decode("ascii", errors="ignore")
                if not ver.startswith("2."):
                    continue
                lib.opj_set_default_decoder_parameters.argtypes = [ctypes.c_void_p]
                lib.opj_set_default_decoder_parameters.restype = None
                lib.opj_create_decompress.argtypes = [ctypes.c_int]
                lib.opj_create_decompress.restype = ctypes.c_void_p
                lib.opj_setup_decoder.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                lib.opj_setup_decoder.restype = ctypes.c_int32
                lib.opj_read_header.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(_OpjImage))]
                lib.opj_read_header.restype = ctypes.c_int32
                lib.opj_decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_OpjImage)]
                lib.opj_decode.restype = ctypes.c_int32
                lib.opj_end_decompress.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                lib.opj_end_decompress.restype = ctypes.c_int32
                lib.opj_destroy_codec.argtypes = [ctypes.c_void_p]
                lib.opj_destroy_codec.restype = None
                lib.opj_image_destroy.argtypes = [ctypes.POINTER(_OpjImage)]
                lib.opj_image_destroy.restype = None
                lib.opj_stream_create.argtypes = [ctypes.c_size_t, ctypes.c_int32]
                lib.opj_stream_create.restype = ctypes.c_void_p
                lib.opj_stream_destroy.argtypes = [ctypes.c_void_p]
                lib.opj_stream_destroy.restype = None
                lib.opj_stream_set_user_data.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
                lib.opj_stream_set_user_data.restype = None
                lib.opj_stream_set_user_data_length.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
                lib.opj_stream_set_user_data_length.restype = None
                lib.opj_stream_set_read_function.argtypes = [ctypes.c_void_p, _OPJ_READ_FN]
                lib.opj_stream_set_read_function.restype = None
                lib.opj_stream_set_skip_function.argtypes = [ctypes.c_void_p, _OPJ_SKIP_FN]
                lib.opj_stream_set_skip_function.restype = None
                lib.opj_stream_set_seek_function.argtypes = [ctypes.c_void_p, _OPJ_SEEK_FN]
                lib.opj_stream_set_seek_function.restype = None
                _OPJ_LIB = lib
                logger.info("Loaded direct OpenJPEG %s fast decoder from %s", ver, cand)
                break
            except Exception as exc:
                logger.debug("Could not load OpenJPEG from %s: %s", cand, exc)
        return _OPJ_LIB


def _read_grib2_message_raw(grib_path: str, byte_offset: int) -> bytes | None:
    """Read a single GRIB2 message starting at exact 64-bit byte_offset."""
    try:
        with open(grib_path, "rb") as fh:
            fh.seek(byte_offset)
            hdr = fh.read(16)
            if len(hdr) < 16 or hdr[:4] != b"GRIB" or hdr[7] != 2:
                return None
            msg_len = struct.unpack(">Q", hdr[8:16])[0]
            if msg_len < 32:
                return None
            body = fh.read(msg_len - 16)
            if len(body) != msg_len - 16:
                return None
            return hdr + body
    except OSError:
        return None


def _sign_mag_i16(raw_u16: int) -> int:
    """Decode a GRIB2 16-bit sign-magnitude integer."""
    return -(raw_u16 & 0x7FFF) if (raw_u16 & 0x8000) else raw_u16


def _parse_grib2_sections(
    raw: bytes,
) -> tuple[memoryview, memoryview, memoryview, memoryview] | None:
    """Extract Section 3, 5, 6, 7 views from a single-field GRIB2 message."""
    mv = memoryview(raw)
    n = len(mv)
    pos = 16
    sec3 = sec5 = sec6 = sec7 = None
    sec7_count = 0
    while pos + 5 <= n:
        if mv[pos : pos + 4] == b"7777":
            break
        slen = struct.unpack_from(">I", mv, pos)[0]
        if slen < 5 or pos + slen > n:
            return None
        snum = mv[pos + 4]
        if snum == 3:
            sec3 = mv[pos : pos + slen]
        elif snum == 5:
            sec5 = mv[pos : pos + slen]
        elif snum == 6:
            sec6 = mv[pos : pos + slen]
        elif snum == 7:
            sec7_count += 1
            if sec7_count > 1:
                return None
            sec7 = mv[pos + 5 : pos + slen]
        pos += slen
    if sec3 is None or sec5 is None or sec6 is None or sec7 is None:
        return None
    return sec3, sec5, sec6, sec7


def _extract_scanning_mode(sec3: memoryview) -> int | None:
    """Return GRIB2 Section 3 scanningMode byte for supported regular 2D grid templates."""
    if len(sec3) < 14:
        return None
    grid_tmpl = struct.unpack_from(">H", sec3, 12)[0]
    if grid_tmpl in (0, 1, 40) and len(sec3) >= 72:
        return int(sec3[71])
    if grid_tmpl == 30 and len(sec3) >= 65:
        return int(sec3[64])
    return None


def _decode_simple_u16(sec7: memoryview, n_pts: int, bpv: int) -> np.ndarray | None:
    """Unpack GRIB2 Template 5.0 simple-packed integers (0..16 bits) into native uint16."""
    if bpv == 0:
        return np.zeros(n_pts, dtype=np.uint16)
    if bpv == 8:
        if len(sec7) < n_pts:
            return None
        return np.frombuffer(sec7, dtype=np.uint8, count=n_pts).astype(np.uint16)
    if bpv == 16:
        if len(sec7) < n_pts * 2:
            return None
        return np.frombuffer(sec7, dtype=">u2", count=n_pts).astype(np.uint16)
    if not (1 <= bpv <= 16):
        return None

    total_bits = n_pts * bpv
    need_bytes = (total_bits + 7) // 8
    if len(sec7) < need_bytes:
        return None

    padded = np.zeros(need_bytes + 4, dtype=np.uint8)
    padded[:need_bytes] = np.frombuffer(sec7, dtype=np.uint8, count=need_bytes)
    bit_offsets = np.arange(n_pts, dtype=np.int64) * bpv
    byte_idx = bit_offsets >> 3
    bit_rem = (bit_offsets & 7).astype(np.uint32)

    word = (
        (padded[byte_idx].astype(np.uint32) << 24)
        | (padded[byte_idx + 1].astype(np.uint32) << 16)
        | (padded[byte_idx + 2].astype(np.uint32) << 8)
    )
    shift = np.uint32(32 - bpv) - bit_rem
    mask = np.uint32((1 << bpv) - 1)
    return ((word >> shift) & mask).astype(np.uint16)


def _decode_ccsds_u16(
    sec5: memoryview,
    sec7: memoryview,
    n_pts: int,
    bpv: int,
) -> np.ndarray | None:
    """Decode GRIB2 Template 5.42 CCSDS payload directly via libaec into uint16."""
    if bpv == 0:
        return np.zeros(n_pts, dtype=np.uint16)
    if not (1 <= bpv <= 16) or len(sec5) < 25:
        return None
    aec = _load_aec_lib()
    if aec is None:
        return None

    ccsds_flags = int(sec5[21])
    block_size = int(sec5[22])
    rsi = int(struct.unpack_from(">H", sec5, 23)[0])

    if bpv <= 8:
        out = np.empty(n_pts, dtype=np.uint8)
    else:
        out = np.empty(n_pts, dtype=">u2")

    src_arr = np.frombuffer(sec7, dtype=np.uint8)
    st = _AecStream()
    st.next_in = src_arr.ctypes.data
    st.avail_in = src_arr.nbytes
    st.next_out = out.ctypes.data
    st.avail_out = out.nbytes
    st.bits_per_sample = bpv
    st.block_size = block_size
    st.rsi = rsi
    st.flags = ccsds_flags | _AEC_DATA_MSB

    rc = aec.aec_buffer_decode(ctypes.byref(st))
    if rc != 0:
        return None
    return out.astype(np.uint16, copy=False)


def _decode_j2k_u16(
    sec7: memoryview,
    n_pts: int,
    bpv: int,
) -> np.ndarray | None:
    """Decode GRIB2 Template 5.40 JPEG2000 codestream directly via OpenJPEG into uint16."""
    if bpv == 0:
        return np.zeros(n_pts, dtype=np.uint16)
    if not (1 <= bpv <= 16) or len(sec7) < 4:
        return None
    opj = _load_openjp2_lib()
    if opj is None:
        return None

    state = _MemStreamState(sec7)

    @_OPJ_READ_FN
    def _cb_read(dst: int, n_bytes: int, _ud: int) -> int:
        rem = state.size - state.pos
        if rem <= 0:
            return ctypes.c_size_t(-1).value
        take = n_bytes if n_bytes < rem else rem
        chunk = state.buf[state.pos : state.pos + take]
        ctypes.memmove(dst, bytes(chunk), take)
        state.pos += take
        return take

    @_OPJ_SKIP_FN
    def _cb_skip(n_bytes: int, _ud: int) -> int:
        new_pos = state.pos + n_bytes
        if new_pos < 0 or new_pos > state.size:
            return -1
        state.pos = new_pos
        return n_bytes

    @_OPJ_SEEK_FN
    def _cb_seek(n_bytes: int, _ud: int) -> int:
        if n_bytes < 0 or n_bytes > state.size:
            return 0
        state.pos = n_bytes
        return 1

    stream = opj.opj_stream_create(_OPJ_STREAM_CHUNK, 1)
    if not stream:
        return None
    codec = None
    image_ptr = ctypes.POINTER(_OpjImage)()
    try:
        opj.opj_stream_set_user_data(stream, None, None)
        opj.opj_stream_set_user_data_length(stream, state.size)
        opj.opj_stream_set_read_function(stream, _cb_read)
        opj.opj_stream_set_skip_function(stream, _cb_skip)
        opj.opj_stream_set_seek_function(stream, _cb_seek)

        codec = opj.opj_create_decompress(_OPJ_CODEC_J2K)
        if not codec:
            return None
        params_buf = ctypes.create_string_buffer(16384)
        opj.opj_set_default_decoder_parameters(params_buf)
        if not opj.opj_setup_decoder(codec, params_buf):
            return None
        if not opj.opj_read_header(stream, codec, ctypes.byref(image_ptr)):
            return None
        if not opj.opj_decode(codec, stream, image_ptr):
            return None
        opj.opj_end_decompress(codec, stream)

        img = image_ptr.contents
        if img.numcomps < 1:
            return None
        comp = img.comps[0]
        count = int(comp.w) * int(comp.h)
        if count != n_pts or not comp.data:
            return None
        arr_i32 = np.ctypeslib.as_array(comp.data, shape=(count,))
        return np.asarray(arr_i32, dtype=np.uint16).copy()
    finally:
        if image_ptr:
            opj.opj_image_destroy(image_ptr)
        if codec:
            opj.opj_destroy_codec(codec)
        opj.opj_stream_destroy(stream)


def _orient_and_slice_2d(
    arr: np.ndarray,
    flip_lat: bool,
    flip_lon: bool,
    lon_split: int | None,
    lon_order: np.ndarray | None,
    stride: int,
    crop_rc: tuple[int, int, int, int] | None,
) -> np.ndarray:
    """Apply exact orientation, longitude unwrap, crop, or stride matching pack_frame_fast."""
    step = max(1, int(stride))
    h, w = arr.shape

    if crop_rc is not None and step == 1:
        r0, r1, c0, c1 = crop_rc
        sub_rows = arr[h - r1 : h - r0][::-1, :] if flip_lat else arr[r0:r1, :]
        if lon_split is not None:
            n_right = w - lon_split
            if c1 <= n_right:
                return np.ascontiguousarray(sub_rows[:, lon_split + c0 : lon_split + c1])
            if c0 >= n_right:
                return np.ascontiguousarray(sub_rows[:, c0 - n_right : c1 - n_right])
            return np.ascontiguousarray(
                np.concatenate((sub_rows[:, lon_split + c0 : w], sub_rows[:, 0 : c1 - n_right]), axis=1)
            )
        if lon_order is not None:
            return np.ascontiguousarray(sub_rows[:, lon_order[c0:c1]])
        if flip_lon:
            return np.ascontiguousarray(sub_rows[:, w - c1 : w - c0][:, ::-1])
        return np.ascontiguousarray(sub_rows[:, c0:c1])

    row_slice = slice(None, None, -step) if flip_lat else slice(None, None, step)
    if lon_split is not None:
        if step > 1:
            right = arr[row_slice, lon_split::step]
            left = arr[row_slice, (lon_split - w) % step : lon_split : step]
            return np.concatenate((right, left), axis=1)
        n_right = w - lon_split
        buf = np.empty_like(arr)
        buf[:, :n_right] = arr[:, lon_split:]
        buf[:, n_right:] = arr[:, :lon_split]
        return buf[::-1, :] if flip_lat else buf
    if lon_order is not None:
        if step > 1:
            return np.ascontiguousarray(arr[row_slice][:, lon_order[::step]])
        out = arr[:, lon_order]
        return out[::-1, :] if flip_lat else out

    col_slice = slice(None, None, -step) if flip_lon else slice(None, None, step)
    if step > 1 or flip_lat or flip_lon:
        return np.ascontiguousarray(arr[row_slice, col_slice])
    return np.ascontiguousarray(arr)


def decode_grib2_packed(
    grib_path: str,
    msg_offset: int | tuple[int, int],
    shape_hw: tuple[int, int],
    transpose_hw: bool,
    flip_lat: bool,
    flip_lon: bool,
    lon_split: int | None,
    lon_order: np.ndarray | None,
    use_uint16: bool,
    stride: int = 1,
    crop_rc: tuple[int, int, int, int] | None = None,
) -> tuple[bytes, str, float, float, int, int] | None:
    """Directly decode and pack one GRIB2 message into WebGL payload bytes.

    Returns None for any unsupported edition/template/scan/multi-field so the
    caller can fall back cleanly to ecCodes.
    """
    if isinstance(msg_offset, tuple):
        return None
    raw = _read_grib2_message_raw(grib_path, int(msg_offset))
    if raw is None:
        return None
    sections = _parse_grib2_sections(raw)
    if sections is None:
        return None
    sec3, sec5, sec6, sec7 = sections

    scan_mode = _extract_scanning_mode(sec3)
    if scan_mode is None or (scan_mode & 0x2F) != 0:
        return None
    alt_row_scan = bool(scan_mode & 0x10)

    if len(sec5) < 20 or len(sec6) < 6:
        return None
    n_packed, drtn = struct.unpack_from(">IH", sec5, 5)
    if drtn not in (0, 40, 42):
        return None

    R = struct.unpack_from(">f", sec5, 11)[0]
    E = _sign_mag_i16(struct.unpack_from(">H", sec5, 15)[0])
    D = _sign_mag_i16(struct.unpack_from(">H", sec5, 17)[0])
    bpv = int(sec5[19])
    if bpv > 16:
        return None

    h, w = int(shape_hw[0]), int(shape_hw[1])
    total_pts = h * w
    bmp_ind = int(sec6[5])
    if bmp_ind == 255:
        if n_packed != total_pts:
            return None
        valid_mask_2d: np.ndarray | None = None
    elif bmp_ind == 0:
        need_bmp_bytes = (total_pts + 7) // 8
        if len(sec6) < 6 + need_bmp_bytes:
            return None
        bmp_bytes = np.frombuffer(sec6[6 : 6 + need_bmp_bytes], dtype=np.uint8)
        valid_flat = np.unpackbits(bmp_bytes, count=total_pts).astype(np.bool_, copy=False)
        if int(valid_flat.sum()) != n_packed:
            return None
        valid_mask_2d = valid_flat.reshape(h, w)
    else:
        return None

    if drtn == 42:
        q_packed = _decode_ccsds_u16(sec5, sec7, n_packed, bpv)
    elif drtn == 40:
        q_packed = _decode_j2k_u16(sec7, n_packed, bpv)
    else:
        q_packed = _decode_simple_u16(sec7, n_packed, bpv)

    if q_packed is None:
        return None

    if valid_mask_2d is not None:
        q_full = np.zeros(total_pts, dtype=np.uint16)
        q_full[valid_mask_2d.ravel()] = q_packed
        q2d = q_full.reshape(h, w)
        if alt_row_scan:
            q2d[1::2, :] = q2d[1::2, ::-1]
            valid_mask_2d = valid_mask_2d.copy()
            valid_mask_2d[1::2, :] = valid_mask_2d[1::2, ::-1]
        if transpose_hw:
            q2d = np.ascontiguousarray(q2d.T)
            valid_mask_2d = np.ascontiguousarray(valid_mask_2d.T)
        valid_sub = _orient_and_slice_2d(
            valid_mask_2d, flip_lat, flip_lon, lon_split, lon_order, stride, crop_rc
        )
    else:
        q2d = q_packed.reshape(h, w)
        if alt_row_scan:
            q2d = q2d.copy()
            q2d[1::2, :] = q2d[1::2, ::-1]
        if transpose_hw:
            q2d = np.ascontiguousarray(q2d.T)
        valid_sub = None

    q_sub = _orient_and_slice_2d(q2d, flip_lat, flip_lon, lon_split, lon_order, stride, crop_rc)
    out_h, out_w = int(q_sub.shape[0]), int(q_sub.shape[1])

    scale = float((2.0 ** E) / (10.0 ** D))
    offset = float(R / (10.0 ** D))

    if valid_sub is not None:
        if not np.any(valid_sub):
            if use_uint16:
                out_u16 = np.full((out_h, out_w), _MISSING_U16, dtype="<u2")
                return out_u16.tobytes(), "uint16", 0.0, 1.0, out_w, out_h
            out_f32 = np.full((out_h, out_w), _NAN_SENTINEL_F32, dtype="<f4")
            return out_f32.tobytes(), "float32", 0.0, 1.0, out_w, out_h
        q_valid = q_sub[valid_sub]
        qmin = int(q_valid.min())
        qmax = int(q_valid.max())
    else:
        qmin = int(q_sub.min())
        qmax = int(q_sub.max())

    fmin = float(np.float32(offset + qmin * scale))
    fmax = float(np.float32(offset + qmax * scale))
    if not (np.isfinite(fmin) and np.isfinite(fmax)):
        fmin, fmax = 0.0, 1.0

    if use_uint16:
        span = fmax - fmin
        if span > 1e-12 and qmax > qmin:
            lut_size = max(qmax + 1, 1 << bpv)
            lut = np.zeros(lut_size, dtype="<u2")
            idx = np.arange(qmin, qmax + 1, dtype=np.float64)
            vals_f = np.float32(offset + idx * scale)
            scaled = np.clip((vals_f - np.float32(fmin)) * np.float32(65534.0 / span), 0.0, 65534.0)
            lut[qmin : qmax + 1] = scaled.astype("<u2")
            packed_u16 = lut[q_sub]
        else:
            packed_u16 = np.zeros((out_h, out_w), dtype="<u2")
        if valid_sub is not None:
            packed_u16[~valid_sub] = _MISSING_U16
        return packed_u16.tobytes(), "uint16", fmin, fmax, out_w, out_h

    data_f32 = q_sub.astype(np.float32)
    data_f32 *= np.float32(scale)
    data_f32 += np.float32(offset)
    if valid_sub is not None:
        data_f32[~valid_sub] = _NAN_SENTINEL_F32
    return np.ascontiguousarray(data_f32, dtype="<f4").tobytes(), "float32", fmin, fmax, out_w, out_h


def decode_grib2_values(
    grib_path: str,
    msg_offset: int | tuple[int, int],
    shape_hw: tuple[int, int],
    transpose_hw: bool = False,
) -> np.ndarray | None:
    """Directly decode one GRIB2 message into a float32 2D array (NaN for missing), or None to fall back."""
    if isinstance(msg_offset, tuple):
        return None
    raw = _read_grib2_message_raw(grib_path, int(msg_offset))
    if raw is None:
        return None
    sections = _parse_grib2_sections(raw)
    if sections is None:
        return None
    sec3, sec5, sec6, sec7 = sections

    scan_mode = _extract_scanning_mode(sec3)
    if scan_mode is None or (scan_mode & 0x2F) != 0:
        return None
    alt_row_scan = bool(scan_mode & 0x10)

    if len(sec5) < 20 or len(sec6) < 6:
        return None
    n_packed, drtn = struct.unpack_from(">IH", sec5, 5)
    if drtn not in (0, 40, 42):
        return None

    R = struct.unpack_from(">f", sec5, 11)[0]
    E = _sign_mag_i16(struct.unpack_from(">H", sec5, 15)[0])
    D = _sign_mag_i16(struct.unpack_from(">H", sec5, 17)[0])
    bpv = int(sec5[19])
    if bpv > 16:
        return None

    h, w = int(shape_hw[0]), int(shape_hw[1])
    total_pts = h * w
    bmp_ind = int(sec6[5])
    if bmp_ind == 255:
        if n_packed != total_pts:
            return None
        valid_mask_2d: np.ndarray | None = None
    elif bmp_ind == 0:
        need_bmp_bytes = (total_pts + 7) // 8
        if len(sec6) < 6 + need_bmp_bytes:
            return None
        bmp_bytes = np.frombuffer(sec6[6 : 6 + need_bmp_bytes], dtype=np.uint8)
        valid_flat = np.unpackbits(bmp_bytes, count=total_pts).astype(np.bool_, copy=False)
        if int(valid_flat.sum()) != n_packed:
            return None
        valid_mask_2d = valid_flat.reshape(h, w)
    else:
        return None

    if drtn == 42:
        q_packed = _decode_ccsds_u16(sec5, sec7, n_packed, bpv)
    elif drtn == 40:
        q_packed = _decode_j2k_u16(sec7, n_packed, bpv)
    else:
        q_packed = _decode_simple_u16(sec7, n_packed, bpv)
    if q_packed is None:
        return None

    scale = np.float32((2.0 ** E) / (10.0 ** D))
    offset = np.float32(R / (10.0 ** D))
    if valid_mask_2d is not None:
        out = np.full(total_pts, np.nan, dtype=np.float32)
        out[valid_mask_2d.ravel()] = q_packed.astype(np.float32) * scale + offset
        data = out.reshape(h, w)
    else:
        data = q_packed.astype(np.float32).reshape(h, w)
        data *= scale
        data += offset

    if alt_row_scan:
        data[1::2, :] = data[1::2, ::-1]
    if transpose_hw:
        data = np.ascontiguousarray(data.T)
    return data
