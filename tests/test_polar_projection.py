"""Unit tests for Polar Stereographic projection math, config normalization, wind rotation, and WebGL2 template."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
GUI_DIR = str(ROOT_DIR / "GUI")
if GUI_DIR not in sys.path:
    sys.path.insert(0, GUI_DIR)

from plotting_backend import DEFAULT_PROJECTION_CONFIG, normalize_projection_config
from presets_and_formulas import PresetStore

PLOT_HTML_PATH = ROOT_DIR / "GUI" / "templates" / "PlotMAP.html"


def _polar_project(
    lat: float,
    lon: float,
    mode: str,
    center_lon: float,
    polar_min_lat: float,
    scale: float,
    pan_x: float,
    pan_y: float,
    width: float,
    height: float,
) -> tuple[float, float] | None:
    """Mirror PlotMAP.html forward polar stereographic projection."""
    deg = math.pi / 180.0
    rho_max = math.tan(((90.0 - polar_min_lat) * math.pi) / 360.0)
    if mode == "polar_north":
        r_norm = math.tan((90.0 - lat) * deg * 0.5) / rho_max
        if r_norm > 1.0005:
            return None
        dlon = (lon - center_lon) * deg
        px = r_norm * math.sin(dlon)
        py = -r_norm * math.cos(dlon)
    elif mode == "polar_south":
        r_norm = math.tan((90.0 + lat) * deg * 0.5) / rho_max
        if r_norm > 1.0005:
            return None
        dlon = (lon - center_lon) * deg
        px = r_norm * math.sin(dlon)
        py = r_norm * math.cos(dlon)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    aspect = width / height
    u = ((px * scale + pan_x) / aspect + 1.0) * 0.5
    v = (1.0 - (py * scale + pan_y)) * 0.5
    return u * width, v * height


def _polar_unproject(
    sx: float,
    sy: float,
    mode: str,
    center_lon: float,
    polar_min_lat: float,
    scale: float,
    pan_x: float,
    pan_y: float,
    width: float,
    height: float,
) -> tuple[float, float] | None:
    """Mirror PlotMAP.html inverse polar stereographic unprojection."""
    aspect = width / height
    u = sx / width
    v = sy / height
    px = (((u * 2.0 - 1.0) * aspect) - pan_x) / scale
    py = ((1.0 - v * 2.0) - pan_y) / scale
    r_norm = math.hypot(px, py)
    if r_norm > 1.0:
        return None
    rho_max = math.tan(((90.0 - polar_min_lat) * math.pi) / 360.0)
    rho = r_norm * rho_max
    rad2deg = 180.0 / math.pi
    if mode == "polar_north":
        lat = 90.0 - 2.0 * math.atan(rho) * rad2deg
        lon = center_lon + math.atan2(px, -py) * rad2deg
    elif mode == "polar_south":
        lat = -90.0 + 2.0 * math.atan(rho) * rad2deg
        lon = center_lon + math.atan2(px, py) * rad2deg
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    lon = ((lon + 180.0) % 360.0) - 180.0
    return lat, lon


def _project_wind_uv(u: float, v: float, mode: str, lon: float, center_lon: float) -> tuple[float, float]:
    """Mirror PlotMAP.html projectWindUV for North and South Polar Stereographic."""
    dlon = math.radians(lon - center_lon)
    c = math.cos(dlon)
    s = math.sin(dlon)
    if mode == "polar_north":
        return u * c - v * s, u * s + v * c
    if mode == "polar_south":
        return u * c + v * s, -u * s + v * c
    return u, v


def _periodic_lon_index(lon: float, lon_min: float, lon_max: float, width: int) -> tuple[int, int, float]:
    """Mirror PlotMAP.html periodic longitude indexing across the dateline seam."""
    lon_span = lon_max - lon_min
    lon_step = lon_span / max(width - 1, 1)
    wrap_lon = (lon_span + lon_step * 1.15) >= 359.5
    assert wrap_lon
    periodic_open = lon_span < 359.95
    d_lon = (lon - lon_min) % 360.0
    if periodic_open:
        fx = (d_lon / 360.0) * width
        x0 = int(math.floor(fx)) % width
        x1 = (x0 + 1) % width
        return x0, x1, fx - math.floor(fx)
    fx = max(0.0, min(1.0, d_lon / lon_span)) * (width - 1)
    x0 = max(0, min(width - 1, int(math.floor(fx))))
    x1 = min(width - 1, x0 + 1)
    return x0, x1, fx - x0


def test_normalize_projection_config_defaults_clamping_and_persistence(tmp_path: Path) -> None:
    """Projection config normalizer validates enums, wraps longitude, clamps latitude, and persists via PresetStore."""
    default_cfg = normalize_projection_config(None)
    assert default_cfg == DEFAULT_PROJECTION_CONFIG

    clamped = normalize_projection_config({
        "mode": "polar_north",
        "centerLon": 225.0,
        "polarMinLat": 85.0,
        "showGraticule": False,
        "showGratLabels": 1,
        "gratSpacing": "15x30",
        "rimStyle": "cyan",
        "discBackdrop": "black",
    })
    assert clamped["mode"] == "polar_north"
    assert clamped["centerLon"] == pytest.approx(-135.0)
    assert clamped["polarMinLat"] == pytest.approx(70.0)
    assert clamped["showGraticule"] is False
    assert clamped["showGratLabels"] is True
    assert clamped["gratSpacing"] == "15x30"
    assert clamped["rimStyle"] == "cyan"
    assert clamped["discBackdrop"] == "black"

    invalid = normalize_projection_config({
        "mode": "unknown_proj",
        "centerLon": "bad",
        "polarMinLat": -20.0,
        "gratSpacing": "99x99",
        "rimStyle": "neon",
        "discBackdrop": "rainbow",
    })
    assert invalid["mode"] == "mercator"
    assert invalid["centerLon"] == 0.0
    assert invalid["polarMinLat"] == 0.0
    assert invalid["gratSpacing"] == "auto"
    assert invalid["rimStyle"] == "crisp"
    assert invalid["discBackdrop"] == "auto"

    store = PresetStore(path=tmp_path / "user_presets.json")
    snap = {"version": 4, "loaded_files": [], "layers": [], "proj_cfg": clamped}
    store.save_last_session(snap)
    reloaded = PresetStore(path=tmp_path / "user_presets.json").load_last_session()
    assert reloaded is not None
    assert reloaded["proj_cfg"] == clamped


@pytest.mark.parametrize("mode", ["polar_north", "polar_south"])
@pytest.mark.parametrize("min_lat", [0.0, 15.0, 20.0, 30.0, 45.0, 60.0])
def test_polar_forward_inverse_roundtrip_with_pan_scale_and_aspect(mode: str, min_lat: float) -> None:
    """Polar stereographic forward and inverse mappings round-trip across cutoffs, pans, scales, and aspect ratios."""
    width, height = 1440.0, 900.0
    center_lon = 45.0
    scale = 1.65
    pan_x, pan_y = -0.22, 0.31
    sign = 1.0 if mode == "polar_north" else -1.0

    for lat_abs in (min_lat + 2.0, min(88.0, min_lat + 20.0), 82.5):
        lat = sign * lat_abs
        for lon in (-165.0, -90.0, 0.0, 45.0, 120.0, 179.0):
            pt = _polar_project(lat, lon, mode, center_lon, min_lat, scale, pan_x, pan_y, width, height)
            assert pt is not None
            back = _polar_unproject(pt[0], pt[1], mode, center_lon, min_lat, scale, pan_x, pan_y, width, height)
            assert back is not None
            assert back[0] == pytest.approx(lat, abs=1e-6)
            dlon = ((back[1] - lon + 540.0) % 360.0) - 180.0
            assert dlon == pytest.approx(0.0, abs=1e-6)

    outside_lat = sign * max(0.0, min_lat - 5.0) if min_lat > 5.0 else -sign * 10.0
    assert _polar_project(outside_lat, 45.0, mode, center_lon, min_lat, scale, pan_x, pan_y, width, height) is None

    r_earth = 6371000.0
    rho_max = math.tan(((90.0 - min_lat) * math.pi) / 360.0)
    rim_r = scale * (height * 0.5)
    mpp_pole = (2.0 * r_earth * rho_max) / rim_r
    mpp_mid = (2.0 * r_earth * rho_max) / (rim_r * (1.0 + (rho_max * 0.5) ** 2))
    assert 0.0 < mpp_mid < mpp_pole


def test_polar_wind_vector_rotation_orthonormality_and_circulation() -> None:
    """Projected wind vectors preserve speed and circulate CCW around North Pole and CW around South Pole."""
    for mode in ("polar_north", "polar_south"):
        for lon in range(-180, 180, 30):
            for u, v in ((18.5, -7.2), (-12.0, 24.0), (0.0, 15.0)):
                pu, pv = _project_wind_uv(u, v, mode, float(lon), 0.0)
                assert math.hypot(pu, pv) == pytest.approx(math.hypot(u, v), abs=1e-12)

    assert _project_wind_uv(10.0, 0.0, "polar_north", 0.0, 0.0) == pytest.approx((10.0, 0.0), abs=1e-9)
    assert _project_wind_uv(10.0, 0.0, "polar_north", 90.0, 0.0) == pytest.approx((0.0, 10.0), abs=1e-9)
    assert _project_wind_uv(10.0, 0.0, "polar_north", 180.0, 0.0) == pytest.approx((-10.0, 0.0), abs=1e-9)
    assert _project_wind_uv(10.0, 0.0, "polar_north", -90.0, 0.0) == pytest.approx((0.0, -10.0), abs=1e-9)

    assert _project_wind_uv(10.0, 0.0, "polar_south", 0.0, 0.0) == pytest.approx((10.0, 0.0), abs=1e-9)
    assert _project_wind_uv(10.0, 0.0, "polar_south", 90.0, 0.0) == pytest.approx((0.0, -10.0), abs=1e-9)
    assert _project_wind_uv(10.0, 0.0, "polar_south", 180.0, 0.0) == pytest.approx((-10.0, 0.0), abs=1e-9)
    assert _project_wind_uv(10.0, 0.0, "polar_south", -90.0, 0.0) == pytest.approx((0.0, 10.0), abs=1e-9)


def test_periodic_global_longitude_wrap_eliminates_dateline_gap() -> None:
    """Global periodic grids wrap smoothly from final column to column 0 with zero discarded seam."""
    x0, x1, tx = _periodic_lon_index(179.875, -180.0, 179.75, 1440)
    assert (x0, x1) == (1439, 0)
    assert tx == pytest.approx(0.5, abs=1e-6)

    x0_c, x1_c, tx_c = _periodic_lon_index(358.75, 0.0, 357.5, 144)
    assert (x0_c, x1_c) == (143, 0)
    assert tx_c == pytest.approx(0.5, abs=1e-6)


def test_plotmap_template_polar_shader_and_api_contracts() -> None:
    """PlotMAP.html registers every fragment uniform, wires wind projection, polar overlays, and export aspect fix."""
    html = PLOT_HTML_PATH.read_text(encoding="utf-8")
    plotmap_dir = PLOT_HTML_PATH.parent / "plotmap"
    all_js = "\n".join(p.read_text(encoding="utf-8") for p in sorted(plotmap_dir.glob("*.js")))

    fs_match = re.search(r"const FS_SRC = `([\s\S]*?)`;", all_js)
    assert fs_match is not None
    fs_src = fs_match.group(1)
    declared_uniforms = set(re.findall(r"uniform\s+\w+\s+(u_\w+)\s*;", fs_src))

    unames_match = re.search(r"const uNames = \[([\s\S]*?)\];", all_js)
    assert unames_match is not None
    registered_uniforms = set(re.findall(r"'(u_\w+)'", unames_match.group(1)))

    assert declared_uniforms == registered_uniforms
    assert {"u_projExtra", "u_isBackdropPass", "u_backdropColor"}.issubset(declared_uniforms)

    assert "function projectWindUV(" in all_js
    assert "const [pu, pv] = projectWindUV(u, v, ll[0], ll[1]);" in all_js
    assert "drawWindBarb(ctx, px, py, pu, pv, spdKt, vScale, col, ll[0] < 0)" in all_js
    assert "function drawNonMercatorGraticule(" in all_js
    assert "function drawDiscRimAndLabels(" in all_js
    assert "function getProjectionState(" in all_js
    assert "render(true, hasExpSize ? W : null, hasExpSize ? H : null);" in all_js
    assert html.count("<script") == html.count("</script>")
