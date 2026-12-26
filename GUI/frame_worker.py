"""Lightweight multiprocessing workers for parallel GRIB/NetCDF frame decoding and quantization."""

from __future__ import annotations

from multiprocessing.shared_memory import SharedMemory

import numpy as np


def _slice_normalized_crop(
    data: np.ndarray,
    crop_rc: tuple[int, int, int, int],
    flip_lat: bool,
    flip_lon: bool,
    lon_split: int | None,
    lon_order: np.ndarray | None,
) -> np.ndarray:
    """Extract an exact (r0:r1, c0:c1) crop in North-to-South, West-to-East normalized coordinates."""
    h, w = data.shape
    r0, r1, c0, c1 = crop_rc

    if flip_lat:
        sub_rows = data[h - r1 : h - r0][::-1, :]
    else:
        sub_rows = data[r0:r1, :]

    if lon_split is not None:
        n_right = w - lon_split
        if c1 <= n_right:
            return np.ascontiguousarray(sub_rows[:, lon_split + c0 : lon_split + c1])
        if c0 >= n_right:
            return np.ascontiguousarray(sub_rows[:, c0 - n_right : c1 - n_right])
        left_part = sub_rows[:, lon_split + c0 : w]
        right_part = sub_rows[:, 0 : c1 - n_right]
        return np.ascontiguousarray(np.concatenate((left_part, right_part), axis=1))

    if lon_order is not None:
        return np.ascontiguousarray(sub_rows[:, lon_order[c0:c1]])

    if flip_lon:
        return np.ascontiguousarray(sub_rows[:, w - c1 : w - c0][:, ::-1])

    return np.ascontiguousarray(sub_rows[:, c0:c1])


def pack_frame_fast(
    data: np.ndarray,
    flip_lat: bool,
    flip_lon: bool,
    lon_split: int | None,
    lon_order: np.ndarray | None,
    use_uint16: bool,
    stride: int = 1,
    crop_rc: tuple[int, int, int, int] | None = None,
) -> tuple[bytes, str, float, float, int, int]:
    """Normalize orientation, optionally crop or stride-downsample big grids, and pack bytes."""
    step = max(1, int(stride))

    if crop_rc is not None and step == 1:
        data = _slice_normalized_crop(data, crop_rc, flip_lat, flip_lon, lon_split, lon_order)
    else:
        row_slice = slice(None, None, -step) if flip_lat else slice(None, None, step)
        if lon_split is not None:
            if step > 1:
                right = data[row_slice, lon_split::step]
                left = data[row_slice, (lon_split - data.shape[1]) % step:lon_split:step]
                data = np.concatenate((right, left), axis=1)
            else:
                w = data.shape[1]
                n_right = w - lon_split
                buf = np.empty_like(data)
                buf[:, :n_right] = data[:, lon_split:]
                buf[:, n_right:] = data[:, :lon_split]
                data = buf[::-1, :] if flip_lat else buf
        elif lon_order is not None:
            if step > 1:
                data = np.ascontiguousarray(data[row_slice][:, lon_order[::step]])
            else:
                data = data[:, lon_order]
                if flip_lat:
                    data = data[::-1, :]
        else:
            col_slice = slice(None, None, -step) if flip_lon else slice(None, None, step)
            if step > 1 or flip_lat or flip_lon:
                data = np.ascontiguousarray(data[row_slice, col_slice])

    out_h, out_w = int(data.shape[0]), int(data.shape[1])

    fmin = float(data.min())
    fmax = float(data.max())
    has_nonfinite = not (np.isfinite(fmin) and np.isfinite(fmax))
    if has_nonfinite:
        with np.errstate(all="ignore"):
            fmin = float(np.nanmin(data))
            fmax = float(np.nanmax(data))
        if not (np.isfinite(fmin) and np.isfinite(fmax)):
            fmin, fmax = 0.0, 1.0

    if use_uint16:
        span = fmax - fmin
        inv_span = (65534.0 / span) if span > 1e-12 else 0.0
        if not has_nonfinite:
            if inv_span > 0.0:
                if not data.flags.writeable or not data.flags.c_contiguous:
                    data = np.array(data, dtype=np.float32, copy=True)
                data -= fmin
                data *= inv_span
                np.clip(data, 0.0, 65534.0, out=data)
                q = data.astype("<u2", copy=False)
            else:
                q = np.zeros(data.shape, dtype="<u2")
        else:
            finite_mask = np.isfinite(data)
            if inv_span > 0.0:
                if not data.flags.writeable or not data.flags.c_contiguous:
                    data = np.array(data, dtype=np.float32, copy=True)
                np.subtract(data, fmin, out=data, where=finite_mask)
                np.multiply(data, inv_span, out=data, where=finite_mask)
                np.clip(data, 0.0, 65534.0, out=data, where=finite_mask)
                data[~finite_mask] = 65535.0
                q = data.astype("<u2", copy=False)
            else:
                q = np.where(finite_mask, np.uint16(0), np.uint16(65535)).astype("<u2", copy=False)
        return q.tobytes(), "uint16", fmin, fmax, out_w, out_h

    if has_nonfinite:
        if not data.flags.writeable:
            data = np.array(data, dtype=np.float32, copy=True)
        np.nan_to_num(data, copy=False, nan=-9.99e30, posinf=-9.99e30, neginf=-9.99e30)
    return np.ascontiguousarray(data, dtype="<f4").tobytes(), "float32", fmin, fmax, out_w, out_h


def _read_grib_values(
    grib_path: str,
    msg_offset: int | tuple[int, int],
    shape_hw: tuple[int, int],
    missing_value: float | None,
    transpose_hw: bool,
) -> np.ndarray:
    """Decode one GRIB message by exact 64-bit byte offset."""
    from cfgrib.dataset import get_values_in_order
    from cfgrib.messages import Message
    from MetPlot.utils.grib64 import decode_message_at_offset

    with open(grib_path, "rb") as fh:
        codes_id = decode_message_at_offset(fh, msg_offset)
    msg = Message(codes_id=codes_id)
    try:
        raw = get_values_in_order(msg, shape_hw)
    finally:
        del msg

    data = np.array(raw, dtype=np.float32, copy=True).reshape(shape_hw)
    if missing_value is not None and np.isfinite(missing_value):
        data[data == missing_value] = np.nan
    if transpose_hw:
        data = np.ascontiguousarray(data.T)
    return data


def decode_grib_into(
    name: str,
    grib_path: str,
    msg_offset: int | tuple[int, int],
    shape_hw: tuple[int, int],
    missing_value: float | None,
    transpose_hw: bool,
) -> None:
    """Send full-resolution values back without pickling the array."""
    data = _read_grib_values(grib_path, msg_offset, shape_hw, missing_value, transpose_hw)
    shared = SharedMemory(name=name)
    try:
        np.ndarray(data.shape, dtype=np.float32, buffer=shared.buf)[:] = data
    finally:
        shared.close()


def decode_grib_frame(
    grib_path: str,
    msg_offset: int | tuple[int, int],
    shape_hw: tuple[int, int],
    missing_value: float | None,
    transpose_hw: bool,
    flip_lat: bool,
    flip_lon: bool,
    lon_split: int | None,
    lon_order: np.ndarray | None,
    use_uint16: bool,
    stride: int = 1,
    crop_rc: tuple[int, int, int, int] | None = None,
) -> tuple[bytes, str, float, float, int, int]:
    """Decode and pack in a worker when the unpacked field cannot be cached."""
    data = _read_grib_values(grib_path, msg_offset, shape_hw, missing_value, transpose_hw)
    return pack_frame_fast(
        data, flip_lat, flip_lon, lon_split, lon_order, use_uint16, stride=stride, crop_rc=crop_rc
    )


def decode_netcdf_frame(
    nc_path: str,
    group_name: str | None,
    var_name: str,
    index_tuple: tuple[int | slice, ...],
    transpose_hw: bool,
    flip_lat: bool,
    flip_lon: bool,
    lon_split: int | None,
    lon_order: np.ndarray | None,
    use_uint16: bool,
    stride: int = 1,
    crop_rc: tuple[int, int, int, int] | None = None,
) -> tuple[bytes, str, float, float, int, int]:
    """Read one 2D slice from a NetCDF4/HDF5 file in a worker process and pack its payload."""
    import netCDF4

    with netCDF4.Dataset(nc_path, "r") as root:
        grp = root.groups[group_name] if (group_name and group_name != "root" and group_name in root.groups) else root
        var = grp.variables[var_name]
        if lon_order is None and (stride > 1 or crop_rc is not None):
            spatial_axes = [i for i, index in enumerate(index_tuple) if isinstance(index, slice)]
            lat_axis, lon_axis = spatial_axes[::-1] if transpose_hw else spatial_axes
            h, w = var.shape[lat_axis], var.shape[lon_axis]
            indices = list(index_tuple)
            if crop_rc is not None:
                r0, r1, c0, c1 = crop_rc
                indices[lat_axis] = slice(h - r1, h - r0) if flip_lat else slice(r0, r1)
                if lon_split is None:
                    indices[lon_axis] = slice(w - c1, w - c0) if flip_lon else slice(c0, c1)
                else:
                    start = (lon_split + c0) % w
                    stop = start + c1 - c0
                    if stop <= w:
                        indices[lon_axis] = slice(start, stop)
                        lon_split = None
                    else:
                        crop_rc = (0, r1 - r0, c0, c1)
            else:
                indices[lat_axis] = slice((h - 1) % stride if flip_lat else 0, None, stride)
                if lon_split is None:
                    indices[lon_axis] = slice((w - 1) % stride if flip_lon else 0, None, stride)
                elif w % stride == 0:
                    indices[lon_axis] = slice(lon_split % stride, None, stride)
                    lon_split //= stride
                else:
                    indices[lat_axis] = slice(None)
            if indices[lat_axis] != slice(None):
                index_tuple = tuple(indices)
                stride = 1
                if lon_split is None:
                    crop_rc = None
        raw = var[index_tuple]
        if np.ma.isMaskedArray(raw):
            data = raw.astype(np.float32, copy=False).filled(np.nan)
        else:
            data = np.array(raw, dtype=np.float32, copy=True)

    if transpose_hw:
        data = np.ascontiguousarray(data.T)

    return pack_frame_fast(
        data, flip_lat, flip_lon, lon_split, lon_order, use_uint16, stride=stride, crop_rc=crop_rc
    )
