"""Zero-auth satellite imagery downloader and geostationary reprojector for MetPlot.

Supports:
- EUMETSAT EUMETView WMS 1.3.0 (MTG-I1 0 deg E and Meteosat-9 IODC 45.5 deg E) -> RGBA NetCDF4
- NOAA GOES-19 (East) and GOES-18 (West) public AWS S3 HTTPS (ABI L2 CMIP) -> Reprojected lat/lon NetCDF4
"""

from __future__ import annotations

import concurrent.futures
import io
import logging
import os
import re
import tempfile
import threading
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np
import pyproj
import xarray as xr
from PIL import Image
from scipy.ndimage import map_coordinates

logger = logging.getLogger(__name__)

EUMETVIEW_WMS_URL = "https://view.eumetsat.int/geoserver/wms"

SATELLITE_SOURCES: dict[str, dict[str, Any]] = {
    "EUMETSAT MTG-I1 (0°E — Europe/Africa/ME)": {
        "provider": "eumetview",
        "default_bbox": (-60.0, 60.0, -65.0, 65.0),
        "native_step_min": 10,
        "default_products": ["mtg_fd:rgb_geocolour"],
        "products": {
            "mtg_fd:rgb_geocolour": "GeoColour RGB (MTG-I1, 10m)",
            "mtg_fd:rgb_truecolour": "True Colour RGB (MTG-I1, 10m)",
            "mtg_fd:rgb_dust": "Dust RGB (MTG-I1, 10m)",
            "mtg_fd:rgb_fog": "Fog / Low Clouds RGB (MTG-I1, 10m)",
            "mtg_fd:rgb_cloudphase": "Cloud Phase RGB (MTG-I1, 10m)",
            "mtg_fd:rgb_cloudtype": "Cloud Type RGB (MTG-I1, 10m)",
            "mtg_fd:rgb_firetemperature": "Fire Temperature RGB (MTG-I1, 10m)",
            "mtg_fd:ir105_hrfi": "FCI IR 10.5 µm (MTG-I1, 10m)",
            "mtg_fd:vis06_hrfi": "FCI VIS 0.6 µm (MTG-I1, 10m)",
            "mtg_fd:h40b": "Blended FCI/LEO Precipitation (MTG-I1, 10m)",
            "mtg_fd:li_afa": "MTG Lightning Imager — Flash Area (5m)",
            "msg_fes:rgb_airmass": "Airmass RGB (MSG 0°, 15m)",
            "msg_fes:rgb_convection": "Severe Convection RGB (MSG 0°, 15m)",
            "msg_fes:wv062": "Water Vapor 6.2 µm (MSG 0°, 15m)",
        },
    },
    "EUMETSAT Meteosat-9 IODC (45.5°E — Middle East/Indian Ocean)": {
        "provider": "eumetview",
        "default_bbox": (-60.0, 60.0, -20.0, 110.0),
        "native_step_min": 15,
        "default_products": ["msg_iodc:rgb_naturalenhncd"],
        "products": {
            "msg_iodc:rgb_naturalenhncd": "Natural Colour Enhanced RGB (IODC, 15m)",
            "msg_iodc:rgb_airmass": "Airmass RGB (IODC, 15m)",
            "msg_iodc:rgb_tropicalairmass": "Tropical Airmass RGB (IODC, 15m)",
            "msg_iodc:rgb_dust": "Dust RGB (IODC, 15m)",
            "msg_iodc:rgb_convection": "Severe Convection RGB (IODC, 15m)",
            "msg_iodc:rgb_fog": "Fog / Low Clouds RGB (IODC, 15m)",
            "msg_iodc:rgb_microphysics": "Day Microphysics RGB (IODC, 15m)",
            "msg_iodc:rgb_ash": "Volcanic Ash RGB (IODC, 15m)",
            "msg_iodc:ir108": "SEVIRI IR 10.8 µm (IODC, 15m)",
            "msg_iodc:wv062": "SEVIRI Water Vapor 6.2 µm (IODC, 15m)",
            "msg_iodc:vis006": "SEVIRI VIS 0.6 µm (IODC, 15m)",
            "msg_iodc:cth": "Cloud Top Height (IODC, 15m)",
            "msg_iodc:h63": "Satellite Precipitation Rate (IODC, 15m)",
        },
    },
    "NOAA GOES-19 (East, 75°W — Americas/Atlantic)": {
        "provider": "goes",
        "bucket": "noaa-goes19",
        "default_bbox": (-60.0, 60.0, -140.0, -10.0),
        "native_step_min": 10,
        "default_products": ["C13"],
    },
    "NOAA GOES-18 (West, 137°W — Pacific/W. Americas)": {
        "provider": "goes",
        "bucket": "noaa-goes18",
        "default_bbox": (-60.0, 60.0, -180.0, -75.0),
        "native_step_min": 10,
        "default_products": ["C13"],
    },
}

GOES_BANDS: dict[str, dict[str, Any]] = {
    "C13": {"label": "Band 13 — Clean IR Window (10.3 µm, °C)", "is_ir": True},
    "C08": {"label": "Band 08 — Upper-Level Water Vapor (6.2 µm, °C)", "is_ir": True},
    "C09": {"label": "Band 09 — Mid-Level Water Vapor (6.9 µm, °C)", "is_ir": True},
    "C10": {"label": "Band 10 — Lower-Level Water Vapor (7.3 µm, °C)", "is_ir": True},
    "C02": {"label": "Band 02 — Red Visible (0.64 µm, Reflectance)", "is_ir": False},
    "C14": {"label": "Band 14 — Longwave IR Window (11.2 µm, °C)", "is_ir": True},
    "C15": {"label": "Band 15 — Dirty IR / Dust Split-Window (12.3 µm, °C)", "is_ir": True},
    "C07": {"label": "Band 07 — Shortwave IR / Fire & Fog (3.9 µm, °C)", "is_ir": True},
    "C01": {"label": "Band 01 — Blue Visible (0.47 µm, Reflectance)", "is_ir": False},
    "C03": {"label": "Band 03 — Veggie Near-IR (0.86 µm, Reflectance)", "is_ir": False},
    "C04": {"label": "Band 04 — Cirrus (1.37 µm, Reflectance)", "is_ir": False},
    "C05": {"label": "Band 05 — Snow / Ice (1.6 µm, Reflectance)", "is_ir": False},
    "C06": {"label": "Band 06 — Cloud Particle Size (2.2 µm, Reflectance)", "is_ir": False},
    "C11": {"label": "Band 11 — Cloud-Top Phase (8.4 µm, °C)", "is_ir": True},
    "C12": {"label": "Band 12 — Ozone (9.6 µm, °C)", "is_ir": True},
    "C16": {"label": "Band 16 — CO2 Longwave IR (13.3 µm, °C)", "is_ir": True},
}

GOES_SECTORS: dict[str, str] = {
    "ABI-L2-CMIPF": "Full Disk (10-min)",
    "ABI-L2-CMIPC": "CONUS (5-min)",
}

SATELLITE_REGION_PRESETS: dict[str, tuple[float, float, float, float] | None] = {
    "Full Satellite Disk": None,
    "Middle East / Gulf": (10.0, 44.0, 24.0, 68.0),
    "Europe & Mediterranean": (28.0, 66.0, -15.0, 42.0),
    "Africa": (-36.0, 38.0, -20.0, 54.0),
    "Indian Ocean & South Asia": (-30.0, 38.0, 35.0, 105.0),
    "North America / CONUS": (15.0, 56.0, -130.0, -58.0),
    "Tropical Atlantic": (0.0, 40.0, -90.0, -10.0),
}

_GOES_SCAN_RE = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")
_S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def _safe_var_name(raw: str) -> str:
    """Sanitize a layer or band identifier into a valid NetCDF variable name."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw).strip()).strip("_")
    return cleaned or "sat_var"


def _normalize_bbox(
    bbox_snwe: tuple[float, float, float, float] | None,
    default_bbox: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Validate and order a (south, north, west, east) bounding box."""
    if bbox_snwe is None:
        return default_bbox
    s, n, w, e = (float(bbox_snwe[0]), float(bbox_snwe[1]), float(bbox_snwe[2]), float(bbox_snwe[3]))
    if s > n:
        s, n = n, s
    if w > e:
        w, e = e, w
    s = max(-89.5, min(89.5, s))
    n = max(-89.5, min(89.5, n))
    w = max(-180.0, min(180.0, w))
    e = max(-180.0, min(180.0, e))
    if n - s < 0.25 or e - w < 0.25:
        raise ValueError("Bounding box span must be at least 0.25 degrees in both latitude and longitude.")
    return (s, n, w, e)


def generate_utc_timestamps(
    start_utc: datetime,
    end_utc: datetime,
    step_minutes: int = 30,
    align_minutes: int = 10,
    max_frames: int = 144,
) -> list[datetime]:
    """Generate aligned UTC timestamps from start_utc to end_utc inclusive."""
    s = start_utc.astimezone(timezone.utc) if start_utc.tzinfo else start_utc.replace(tzinfo=timezone.utc)
    e = end_utc.astimezone(timezone.utc) if end_utc.tzinfo else end_utc.replace(tzinfo=timezone.utc)
    if s > e:
        s, e = e, s

    align = max(1, int(align_minutes))
    step = max(1, int(step_minutes))

    e_aligned = e.replace(second=0, microsecond=0)
    e_aligned = e_aligned - timedelta(minutes=e_aligned.minute % align)

    s_aligned = s.replace(second=0, microsecond=0)
    rem = s_aligned.minute % align
    if rem != 0:
        s_aligned = s_aligned + timedelta(minutes=align - rem)

    if s_aligned > e_aligned:
        return [e_aligned]

    stamps: list[datetime] = []
    cur = s_aligned
    delta = timedelta(minutes=step)
    while cur <= e_aligned and len(stamps) < max_frames:
        stamps.append(cur)
        cur += delta
    return stamps or [e_aligned]


def compute_wms_dimensions(
    bbox_snwe: tuple[float, float, float, float],
    max_width: int = 1280,
) -> tuple[int, int]:
    """Compute aspect-preserving (width, height) pixel dimensions for an EPSG:4326 WMS request."""
    south, north, west, east = bbox_snwe
    lat_span = max(0.25, float(north) - float(south))
    lon_span = max(0.25, float(east) - float(west))
    cap = max(128, min(4096, int(max_width)))
    aspect = lon_span / lat_span
    if aspect >= 1.0:
        width = cap
        height = int(round(cap / aspect))
    else:
        height = cap
        width = int(round(cap * aspect))
    width = max(64, min(cap, width))
    height = max(64, min(cap, height))
    return width, height


def build_eumetview_url(
    layer: str,
    bbox_snwe: tuple[float, float, float, float],
    width: int,
    height: int,
    dt_utc: datetime | None = None,
    base_url: str = EUMETVIEW_WMS_URL,
) -> str:
    """Build a WMS 1.3.0 EPSG:4326 GetMap URL using strict (south, west, north, east) BBOX order."""
    south, north, west, east = bbox_snwe
    params: dict[str, str] = {
        "service": "WMS",
        "version": "1.3.0",
        "request": "GetMap",
        "layers": str(layer),
        "styles": "",
        "format": "image/png",
        "transparent": "true",
        "crs": "EPSG:4326",
        "bbox": f"{south:.4f},{west:.4f},{north:.4f},{east:.4f}",
        "width": str(int(width)),
        "height": str(int(height)),
    }
    if dt_utc is not None:
        dt_norm = dt_utc.astimezone(timezone.utc) if dt_utc.tzinfo else dt_utc.replace(tzinfo=timezone.utc)
        params["time"] = dt_norm.strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"{base_url}?{urllib.parse.urlencode(params)}"


def download_eumetview_to_netcdf(
    source_name: str,
    layers: list[str],
    bbox_snwe: tuple[float, float, float, float] | None,
    timestamps: list[datetime],
    out_path: str | Path,
    max_width: int = 1280,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    http_client: httpx.Client | None = None,
) -> Path:
    """Download one or more EUMETView WMS layers across timestamps into a MetPlot RGBA NetCDF4 file."""
    if not layers:
        raise ValueError("Select at least one EUMETView satellite product.")
    if not timestamps:
        raise ValueError("At least one UTC timestamp is required.")

    src_cfg = SATELLITE_SOURCES.get(source_name, {})
    default_bbox = src_cfg.get("default_bbox", (-60.0, 60.0, -65.0, 65.0))
    bbox = _normalize_bbox(bbox_snwe, default_bbox)
    width, height = compute_wms_dimensions(bbox, max_width=max_width)
    products_map = src_cfg.get("products") or {}

    tasks = [(lyr, dt) for lyr in layers for dt in timestamps]
    total_tasks = len(tasks)
    done_count = 0
    done_lock = threading.Lock()
    results: dict[tuple[str, datetime], np.ndarray] = {}

    own_client = http_client is None
    client = http_client or httpx.Client(timeout=30.0, follow_redirects=True)

    def _fetch_one(lyr: str, dt: datetime) -> tuple[str, datetime, np.ndarray | None]:
        if cancel_event is not None and cancel_event.is_set():
            return lyr, dt, None
        url = build_eumetview_url(lyr, bbox, width, height, dt)
        for attempt in range(2):
            if cancel_event is not None and cancel_event.is_set():
                return lyr, dt, None
            try:
                resp = client.get(url)
                ctype = (resp.headers.get("content-type") or "").lower()
                if resp.status_code == 200 and "image" in ctype and len(resp.content) > 64:
                    with Image.open(io.BytesIO(resp.content)) as im:
                        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
                    if rgba.shape == (height, width, 4):
                        return lyr, dt, rgba
                logger.warning("EUMETView non-image response (%s, %s) for %s @ %s", resp.status_code, ctype, lyr, dt)
            except Exception as exc:
                logger.warning("EUMETView fetch attempt %d failed for %s @ %s: %s", attempt + 1, lyr, dt, exc)
        return lyr, dt, None

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6, thread_name_prefix="sat-wms") as pool:
            futs = [pool.submit(_fetch_one, lyr, dt) for lyr, dt in tasks]
            for fut in concurrent.futures.as_completed(futs):
                lyr, dt, rgba = fut.result()
                if rgba is not None:
                    results[(lyr, dt)] = rgba
                with done_lock:
                    done_count += 1
                    cur_done = done_count
                if progress_cb is not None:
                    progress_cb(
                        0.85 * (cur_done / max(1, total_tasks)),
                        f"Downloaded {cur_done}/{total_tasks} satellite frames...",
                    )
                if cancel_event is not None and cancel_event.is_set():
                    for pending in futs:
                        pending.cancel()
                    raise RuntimeError("Satellite download cancelled by user.")
    finally:
        if own_client:
            client.close()

    valid_times = [dt for dt in timestamps if any((lyr, dt) in results for lyr in layers)]
    if not valid_times:
        raise RuntimeError(
            "No valid EUMETView satellite frames were retrieved for the requested timestamps and region."
        )

    if progress_cb is not None:
        progress_cb(0.90, "Writing RGBA NetCDF4...")

    south, north, west, east = bbox
    lats = np.linspace(north, south, height, dtype=np.float64)
    lons = np.linspace(west, east, width, dtype=np.float64)
    time_coords = np.array([np.datetime64(dt.replace(tzinfo=None), "ns") for dt in valid_times])
    ch_coords = np.array(["R", "G", "B", "A"])

    data_vars: dict[str, xr.DataArray] = {}
    for lyr in layers:
        stack = np.zeros((len(valid_times), height, width, 4), dtype=np.uint8)
        has_any = False
        for ti, dt in enumerate(valid_times):
            frame = results.get((lyr, dt))
            if frame is not None:
                stack[ti] = frame
                has_any = True
        if not has_any:
            continue
        vname = _safe_var_name(lyr)
        data_vars[vname] = xr.DataArray(
            stack,
            dims=("time", "latitude", "longitude", "channel"),
            coords={
                "time": time_coords,
                "latitude": ("latitude", lats, {"units": "degrees_north", "standard_name": "latitude"}),
                "longitude": ("longitude", lons, {"units": "degrees_east", "standard_name": "longitude"}),
                "channel": ch_coords,
            },
            name=vname,
            attrs={
                "long_name": str(products_map.get(lyr, lyr)),
                "wms_layer": str(lyr),
                "source": str(source_name),
                "metplot_rgb": 1,
            },
        )

    if not data_vars:
        raise RuntimeError("Failed to assemble any EUMETView satellite variables.")

    ds = xr.Dataset(
        data_vars,
        attrs={
            "title": f"MetPlot Satellite Imagery — {source_name}",
            "source": EUMETVIEW_WMS_URL,
            "Conventions": "CF-1.8",
        },
    )
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoding = {vn: {"zlib": True, "complevel": 4, "dtype": "uint8"} for vn in ds.data_vars}
    ds.to_netcdf(str(target), engine="netcdf4", encoding=encoding)
    if progress_cb is not None:
        progress_cb(1.0, f"Saved {target.name}")
    return target


def parse_goes_scan_time(key: str) -> datetime | None:
    """Parse scan start UTC timestamp from a GOES ABI filename key."""
    m = _GOES_SCAN_RE.search(key)
    if not m:
        return None
    year, doy, hh, mm, ss = (int(m.group(i)) for i in range(1, 6))
    base = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1, hours=hh, minutes=mm, seconds=ss)
    return base


def list_goes_keys_for_hour(
    client: httpx.Client,
    bucket: str,
    product: str,
    dt_hour_utc: datetime,
    band_code: str,
) -> list[tuple[datetime, str]]:
    """List GOES ABI S3 object keys for one UTC hour and band using public ListObjectsV2 HTTPS."""
    dt_norm = dt_hour_utc.astimezone(timezone.utc) if dt_hour_utc.tzinfo else dt_hour_utc.replace(tzinfo=timezone.utc)
    doy = dt_norm.timetuple().tm_yday
    prefix = f"{product}/{dt_norm.year}/{doy:03d}/{dt_norm.hour:02d}/OR_{product}-"
    url = f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={urllib.parse.quote(prefix, safe='/')}"
    resp = client.get(url)
    if resp.status_code != 200:
        logger.warning("GOES S3 list returned HTTP %s for %s", resp.status_code, url)
        return []

    band_tag = f"{band_code.upper()}_"
    root = ET.fromstring(resp.text)
    found: list[tuple[datetime, str]] = []
    for elem in root.findall(f".//{_S3_NS}Key"):
        key = (elem.text or "").strip()
        if not key.endswith(".nc") or band_tag not in key:
            continue
        scan_dt = parse_goes_scan_time(key)
        if scan_dt is not None:
            found.append((scan_dt, key))
    found.sort(key=lambda item: item[0])
    return found


def reproject_goes_cmi_to_latlon(
    ds: xr.Dataset,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
    convert_ir_to_celsius: bool = True,
) -> np.ndarray:
    """Reproject a GOES ABI L2 CMI geostationary dataset onto a regular (lat, lon) grid."""
    proj = ds["goes_imager_projection"]
    h = float(proj.attrs["perspective_point_height"])
    lon0 = float(proj.attrs["longitude_of_projection_origin"])
    a = float(proj.attrs.get("semi_major_axis", 6378137.0))
    b = float(proj.attrs.get("semi_minor_axis", 6356752.31414))
    sweep = str(proj.attrs.get("sweep_angle_axis", "x"))

    x_rad_axis = np.asarray(ds["x"].values, dtype=np.float64)
    y_rad_axis = np.asarray(ds["y"].values, dtype=np.float64)
    cmi = np.asarray(ds["CMI"].values, dtype=np.float64)

    crs_geos = pyproj.CRS.from_dict(
        {
            "proj": "geos",
            "h": h,
            "lon_0": lon0,
            "sweep": sweep,
            "a": a,
            "b": b,
        }
    )
    transformer = pyproj.Transformer.from_crs("EPSG:4326", crs_geos, always_xy=True)

    lon2d, lat2d = np.meshgrid(np.asarray(target_lons, dtype=np.float64), np.asarray(target_lats, dtype=np.float64))
    dlon = ((lon2d - lon0 + 180.0) % 360.0) - 180.0
    cos_c = np.cos(np.deg2rad(lat2d)) * np.cos(np.deg2rad(dlon))
    visible = cos_c > (a / (a + h))

    x_m, y_m = transformer.transform(lon2d, lat2d)
    x_rad = np.where(visible & np.isfinite(x_m), x_m / h, np.nan)
    y_rad = np.where(visible & np.isfinite(y_m), y_m / h, np.nan)

    dx = float(x_rad_axis[-1] - x_rad_axis[0]) / max(1, len(x_rad_axis) - 1)
    dy = float(y_rad_axis[-1] - y_rad_axis[0]) / max(1, len(y_rad_axis) - 1)
    ix = (x_rad - x_rad_axis[0]) / dx
    iy = (y_rad - y_rad_axis[0]) / dy

    in_bounds = (
        visible
        & np.isfinite(ix)
        & np.isfinite(iy)
        & (ix >= 0.0)
        & (ix <= len(x_rad_axis) - 1.0)
        & (iy >= 0.0)
        & (iy <= len(y_rad_axis) - 1.0)
    )

    valid_src = np.isfinite(cmi)
    cmi_filled = np.where(valid_src, cmi, 0.0)
    ix_safe = np.where(in_bounds, ix, -10.0)
    iy_safe = np.where(in_bounds, iy, -10.0)

    sampled = map_coordinates(cmi_filled, [iy_safe, ix_safe], order=1, mode="constant", cval=0.0)
    weights = map_coordinates(valid_src.astype(np.float64), [iy_safe, ix_safe], order=1, mode="constant", cval=0.0)
    out = np.where(in_bounds & (weights > 0.99), sampled / np.maximum(weights, 1e-6), np.nan)

    units_raw = str(ds["CMI"].attrs.get("units") or "").strip().upper()
    if convert_ir_to_celsius and units_raw == "K":
        out = out - 273.15
    return out.astype(np.float32)


def download_goes_to_netcdf(
    source_name: str,
    bands: list[str],
    bbox_snwe: tuple[float, float, float, float] | None,
    timestamps: list[datetime],
    out_path: str | Path,
    resolution_deg: float = 0.05,
    sector: str = "ABI-L2-CMIPF",
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    http_client: httpx.Client | None = None,
) -> Path:
    """Download NOAA GOES-19/18 ABI L2 bands from public S3 HTTPS, reproject to lat/lon, and write NetCDF4."""
    if not bands:
        raise ValueError("Select at least one GOES ABI band.")
    if not timestamps:
        raise ValueError("At least one UTC timestamp is required.")
    if source_name not in SATELLITE_SOURCES or SATELLITE_SOURCES[source_name]["provider"] != "goes":
        raise ValueError(f"Unsupported GOES source: {source_name}")

    src_cfg = SATELLITE_SOURCES[source_name]
    bucket = str(src_cfg["bucket"])
    bbox = _normalize_bbox(bbox_snwe, src_cfg["default_bbox"])
    south, north, west, east = bbox

    res = max(0.01, min(1.0, float(resolution_deg)))
    n_lat = min(2048, max(8, int(round((north - south) / res)) + 1))
    n_lon = min(2048, max(8, int(round((east - west) / res)) + 1))
    target_lats = np.linspace(north, south, n_lat, dtype=np.float64)
    target_lons = np.linspace(west, east, n_lon, dtype=np.float64)

    hours_needed = sorted({dt.replace(minute=0, second=0, microsecond=0) for dt in timestamps})
    hours_with_pad = sorted(
        {h + timedelta(hours=d) for h in hours_needed for d in (-1, 0, 1)}
    )

    own_client = http_client is None
    client = http_client or httpx.Client(timeout=45.0, follow_redirects=True)

    try:
        if progress_cb is not None:
            progress_cb(0.05, f"Listing {bucket} scans on AWS S3...")

        band_scans: dict[str, list[tuple[datetime, str]]] = {}
        for b in bands:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Satellite download cancelled by user.")
            entries: list[tuple[datetime, str]] = []
            for hr in hours_with_pad:
                entries.extend(list_goes_keys_for_hour(client, bucket, sector, hr, b))
            band_scans[b] = entries

        matched_jobs: list[tuple[str, int, datetime, str]] = []
        max_dt_sec = 900.0
        for b in bands:
            avail = band_scans.get(b) or []
            if not avail:
                continue
            for ti, target_dt in enumerate(timestamps):
                best = min(avail, key=lambda item: abs((item[0] - target_dt).total_seconds()))
                if abs((best[0] - target_dt).total_seconds()) <= max_dt_sec:
                    matched_jobs.append((b, ti, best[0], best[1]))

        if not matched_jobs:
            raise RuntimeError(
                f"No {sector} scans found on {bucket} within ±15 min of the requested UTC timestamps."
            )

        grids: dict[str, dict[int, np.ndarray]] = {b: {} for b in bands}
        actual_times: dict[int, datetime] = {}
        total_jobs = len(matched_jobs)

        for idx, (band, ti, scan_dt, key) in enumerate(matched_jobs, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Satellite download cancelled by user.")
            if progress_cb is not None:
                progress_cb(
                    0.10 + 0.80 * ((idx - 1) / max(1, total_jobs)),
                    f"Downloading & reprojecting {band} ({idx}/{total_jobs})...",
                )
            file_url = f"https://{bucket}.s3.amazonaws.com/{key}"
            tmp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tf:
                    tmp_path = tf.name
                    with client.stream("GET", file_url) as resp:
                        if resp.status_code != 200:
                            logger.warning("Failed to download %s (HTTP %s)", key, resp.status_code)
                            continue
                        for chunk in resp.iter_bytes(chunk_size=131072):
                            if cancel_event is not None and cancel_event.is_set():
                                raise RuntimeError("Satellite download cancelled by user.")
                            tf.write(chunk)
                with xr.open_dataset(tmp_path) as ds_raw:
                    is_ir = bool(GOES_BANDS.get(band, {}).get("is_ir", True))
                    reproj = reproject_goes_cmi_to_latlon(
                        ds_raw,
                        target_lats=target_lats,
                        target_lons=target_lons,
                        convert_ir_to_celsius=is_ir,
                    )
                grids[band][ti] = reproj
                actual_times.setdefault(ti, scan_dt)
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

        valid_tis = sorted(actual_times.keys())
        if not valid_tis:
            raise RuntimeError("No GOES ABI frames were successfully downloaded and reprojected.")

        if progress_cb is not None:
            progress_cb(0.92, "Writing reprojected GOES NetCDF4...")

        time_coords = np.array([np.datetime64(actual_times[ti].replace(tzinfo=None), "ns") for ti in valid_tis])
        data_vars: dict[str, xr.DataArray] = {}
        for band in bands:
            if not grids[band]:
                continue
            stack = np.full((len(valid_tis), n_lat, n_lon), np.nan, dtype=np.float32)
            for out_i, ti in enumerate(valid_tis):
                if ti in grids[band]:
                    stack[out_i] = grids[band][ti]
            bmeta = GOES_BANDS.get(band, {"label": band, "is_ir": True})
            units = "°C" if bmeta["is_ir"] else "reflectance"
            vname = f"abi_{band.lower()}"
            data_vars[vname] = xr.DataArray(
                stack,
                dims=("time", "latitude", "longitude"),
                coords={
                    "time": time_coords,
                    "latitude": ("latitude", target_lats, {"units": "degrees_north", "standard_name": "latitude"}),
                    "longitude": ("longitude", target_lons, {"units": "degrees_east", "standard_name": "longitude"}),
                },
                name=vname,
                attrs={
                    "long_name": str(bmeta["label"]),
                    "units": units,
                    "abi_band": band,
                    "source": source_name,
                    "sector": sector,
                },
            )

        ds_out = xr.Dataset(
            data_vars,
            attrs={
                "title": f"MetPlot Satellite Imagery — {source_name} ({sector})",
                "source": f"s3://{bucket}/{sector}",
                "Conventions": "CF-1.8",
            },
        )
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        encoding = {vn: {"zlib": True, "complevel": 4, "dtype": "float32"} for vn in ds_out.data_vars}
        ds_out.to_netcdf(str(target), engine="netcdf4", encoding=encoding)
        if progress_cb is not None:
            progress_cb(1.0, f"Saved {target.name}")
        return target
    finally:
        if own_client:
            client.close()
