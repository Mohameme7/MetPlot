"""Offline unit and round-trip tests for MetPlot's satellite downloader and WebGL2 RGBA pipeline."""

from __future__ import annotations

import io
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import xarray as xr
from PIL import Image

ROOT_DIR = str(Path(__file__).resolve().parents[1])
GUI_DIR = str(Path(__file__).resolve().parents[1] / "GUI")
for _p in (ROOT_DIR, GUI_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from MetPlot.Downloader.satellite import (  # noqa: E402
    build_eumetview_url,
    compute_wms_dimensions,
    download_eumetview_to_netcdf,
    download_goes_to_netcdf,
    generate_utc_timestamps,
    parse_goes_scan_time,
    reproject_goes_cmi_to_latlon,
)
from nd_plotter import resolve_matplotlib_cmap  # noqa: E402
from plotting_backend import BUILTIN_COLORMAPS, DatasetManager  # noqa: E402


def _make_png_bytes(width: int, height: int, rgba: tuple[int, int, int, int]) -> bytes:
    """Create a valid RGBA PNG byte buffer of uniform color."""
    arr = np.zeros((height, width, 4), dtype=np.uint8)
    arr[..., 0] = rgba[0]
    arr[..., 1] = rgba[1]
    arr[..., 2] = rgba[2]
    arr[..., 3] = rgba[3]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _make_synthetic_goes_nc_bytes(lon0: float = -75.0, temp_k: float = 230.0) -> bytes:
    """Build a synthetic GOES ABI-L2-CMIPF NetCDF4 buffer with exact geostationary metadata."""
    h = 35786023.0
    a = 6378137.0
    b = 6356752.31414
    x = np.linspace(-0.15, 0.15, 65, dtype=np.float64)
    y = np.linspace(0.15, -0.15, 65, dtype=np.float64)
    cmi = np.full((len(y), len(x)), temp_k, dtype=np.float32)

    proj = xr.DataArray(
        np.int32(0),
        attrs={
            "perspective_point_height": h,
            "semi_major_axis": a,
            "semi_minor_axis": b,
            "longitude_of_projection_origin": lon0,
            "latitude_of_projection_origin": 0.0,
            "grid_mapping_name": "geostationary",
            "sweep_angle_axis": "x",
        },
    )
    ds = xr.Dataset(
        {
            "CMI": (("y", "x"), cmi, {"units": "K", "long_name": "ABI Clean IR"}),
            "goes_imager_projection": proj,
        },
        coords={"x": x, "y": y},
    )
    return bytes(ds.to_netcdf())


def test_generate_utc_timestamps_alignment():
    """Timestamp generator aligns cleanly to native satellite cadence and caps count."""
    s = datetime(2026, 12, 12, 10, 4, tzinfo=timezone.utc)
    e = datetime(2026, 12, 12, 12, 7, tzinfo=timezone.utc)
    stamps = generate_utc_timestamps(s, e, step_minutes=30, align_minutes=10)
    assert stamps[0] == datetime(2026, 12, 12, 10, 10, tzinfo=timezone.utc)
    assert stamps[-1] == datetime(2026, 12, 12, 11, 40, tzinfo=timezone.utc)
    assert len(stamps) == 4


def test_build_eumetview_url_wms130_axis_order():
    """WMS 1.3.0 EPSG:4326 URL uses strict south,west,north,east BBOX ordering."""
    dt = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    url = build_eumetview_url("mtg_fd:rgb_geocolour", (10.0, 45.0, 20.0, 65.0), 512, 400, dt)
    assert "version=1.3.0" in url
    assert "crs=EPSG%3A4326" in url
    assert "bbox=10.0000%2C20.0000%2C45.0000%2C65.0000" in url
    assert "transparent=true" in url
    assert "time=2026-12-12T12%3A00%3A00Z" in url


def test_eumetview_download_and_dataset_manager_rgba_roundtrip(tmp_path: Path):
    """Mocked EUMETView RGBA NetCDF loads as is_rgb=True and serves rgba8 binary frames."""
    bbox = (10.0, 42.0, 24.0, 64.0)
    w, h = compute_wms_dimensions(bbox, max_width=128)
    png_t0 = _make_png_bytes(w, h, (200, 110, 40, 255))
    png_t1 = _make_png_bytes(w, h, (50, 180, 240, 200))

    def _handler(request: httpx.Request) -> httpx.Response:
        body = png_t0 if "12%3A00%3A00Z" in str(request.url) else png_t1
        return httpx.Response(200, headers={"content-type": "image/png"}, content=body)

    ts = [
        datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 12, 12, 30, tzinfo=timezone.utc),
    ]
    out_nc = tmp_path / "eumet_test.nc"
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        saved = download_eumetview_to_netcdf(
            source_name="EUMETSAT Meteosat-9 IODC (45.5°E — Middle East/Indian Ocean)",
            layers=["msg_iodc:rgb_dust"],
            bbox_snwe=bbox,
            timestamps=ts,
            out_path=out_nc,
            max_width=128,
            http_client=client,
        )

    assert saved.is_file()
    dm = DatasetManager()
    try:
        meta = dm.load_file(saved)
        assert len(meta["variables"]) == 1
        v0 = meta["variables"][0]
        assert v0["is_rgb"] is True
        assert v0["extra_dims"] == []
        assert len(v0["times"]) == 2

        assert dm.get_global_minmax(v0["key"]) == (0.0, 255.0)

        payload, fmeta = dm.get_frame(v0["key"], time_idx=1)
        assert fmeta["dtype"] == "rgba8"
        assert fmeta["isRgb"] is True
        arr = np.frombuffer(payload, dtype=np.uint8).reshape((fmeta["height"], fmeta["width"], 4))
        assert arr.shape == (h, w, 4)
        assert tuple(arr[h // 2, w // 2]) == (50, 180, 240, 200)
    finally:
        dm.close()


def test_goes_reprojection_horizon_mask_and_download_roundtrip(tmp_path: Path):
    """GOES geostationary reprojection converts K->C, masks far side of Earth, and round-trips into DatasetManager."""
    goes_bytes = _make_synthetic_goes_nc_bytes(lon0=-75.0, temp_k=230.0)
    tmp_raw = tmp_path / "raw_goes.nc"
    tmp_raw.write_bytes(goes_bytes)

    with xr.open_dataset(str(tmp_raw)) as ds_raw:
        lats = np.array([0.0, 20.0], dtype=np.float64)
        lons = np.array([-75.0, 105.0], dtype=np.float64)
        out = reproject_goes_cmi_to_latlon(ds_raw, lats, lons, convert_ir_to_celsius=True)
        assert np.isclose(out[0, 0], 230.0 - 273.15, atol=0.1)
        assert np.isnan(out[0, 1])

    sample_key = "ABI-L2-CMIPF/2026/346/12/OR_ABI-L2-CMIPF-M6C13_G19_s20263461200208_e20263461209527_c20263461209574.nc"
    assert parse_goes_scan_time(sample_key) == datetime(2026, 12, 12, 12, 0, 20, tzinfo=timezone.utc)

    list_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"<Contents><Key>{sample_key}</Key></Contents>"
        "</ListBucketResult>"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if "list-type=2" in str(request.url):
            return httpx.Response(200, headers={"content-type": "application/xml"}, text=list_xml)
        return httpx.Response(200, headers={"content-type": "application/x-netcdf"}, content=goes_bytes)

    out_nc = tmp_path / "goes_c13.nc"
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        saved = download_goes_to_netcdf(
            source_name="NOAA GOES-19 (East, 75°W — Americas/Atlantic)",
            bands=["C13"],
            bbox_snwe=(-10.0, 20.0, -90.0, -60.0),
            timestamps=[datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)],
            out_path=out_nc,
            resolution_deg=1.0,
            http_client=client,
        )

    assert saved.is_file()
    dm = DatasetManager()
    try:
        meta = dm.load_file(saved)
        v0 = meta["variables"][0]
        assert v0["var_name"] == "abi_c13"
        assert v0["units"] == "°C"
        assert v0["is_rgb"] is False
        payload, fmeta = dm.get_frame(v0["key"], time_idx=0)
        arr = np.frombuffer(payload, dtype=np.float32).reshape((fmeta["height"], fmeta["width"]))
        assert np.isclose(float(np.nanmedian(arr)), 230.0 - 273.15, atol=0.1)
    finally:
        dm.close()


def test_satellite_builtin_colormaps():
    """New IR Enhanced and Water Vapor colormaps are registered and usable in Matplotlib."""
    for name in ("IR Enhanced (Cloud Tops °C)", "Water Vapor (WV °C)"):
        assert name in BUILTIN_COLORMAPS
        assert len(BUILTIN_COLORMAPS[name]) >= 5
        cm = resolve_matplotlib_cmap(name)
        assert cm is not None
