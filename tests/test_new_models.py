"""Unit tests for ECMWF-ENS, GEFS (NOMADS), and UKMO Global 10km parsers and catalogs."""

from __future__ import annotations

import json
import os
import tempfile
from unittest import mock

import numpy as np
import pytest
import xarray as xr

from MetPlot.Downloader.Parsers.ecmwf import ECMWFUSE
from MetPlot.Downloader.Parsers.ModelAbstract import Selection
from MetPlot.Downloader.Parsers.NomadsUtils import GEFSParse, GEFSUSE
from MetPlot.Downloader.Parsers.ukmo import UKMOUSE
from MetPlot.Variables import catalog_path


@pytest.mark.parametrize(
    "subdir,min_vars,min_levels",
    [
        ("ECMWF/IFS_ENS", 50, 14),
        ("ECMWF/AIFS_ENS", 25, 14),
        ("GEFS/0P50", 25, 20),
        ("GEFS/0P25", 30, 10),
        ("UKMO/GLOBAL", 60, 35),
    ],
)
def test_new_catalogs_exist_and_parse(subdir: str, min_vars: int, min_levels: int):
    params_file = catalog_path(subdir, "MERGED_PARAMS.json")
    levels_file = catalog_path(subdir, "VERTICAL_LEVELS.txt")
    assert os.path.isfile(params_file)
    assert os.path.isfile(levels_file)

    with open(params_file, encoding="utf-8") as fh:
        params = json.load(fh)
    with open(levels_file, encoding="utf-8") as fh:
        levels = [ln.strip() for ln in fh if ln.strip()]

    assert len(params) >= min_vars
    assert len(levels) >= min_levels
    for key, info in params.items():
        assert isinstance(key, str) and key
        assert isinstance(info, dict)
        assert info.get("name")
        assert isinstance(info.get("levels"), list)


def test_ecmwf_ens_ifs_index_matching_and_member_filter():
    dir_html = """
    <a href="/forecasts/20261204/00z/ifs/0p25/enfo/20261204000000-0h-enfo-ef.index">0h</a>
    <a href="/forecasts/20261204/00z/ifs/0p25/enfo/20261204000000-6h-enfo-ef.index">6h</a>
    <a href="/forecasts/20261204/00z/ifs/0p25/enfo/20261204000000-6h-enfo-ep.index">6h-ep</a>
    """
    idx_lines = "\n".join(
        [
            json.dumps({"param": "2t", "levtype": "sfc", "type": "pf", "number": "1", "_offset": 0, "_length": 1000}),
            json.dumps({"param": "2t", "levtype": "sfc", "type": "pf", "number": "2", "_offset": 1000, "_length": 1200}),
            json.dumps({"param": "t", "levtype": "pl", "levelist": "850", "type": "pf", "number": "1", "_offset": 2200, "_length": 800}),
            json.dumps({"param": "t", "levtype": "pl", "levelist": "500", "type": "pf", "number": "1", "_offset": 3000, "_length": 800}),
        ]
    )

    model = ECMWFUSE("IFS_ENS_0P25")
    assert model.member_options() is not None
    assert ECMWFUSE("IFS_0P25").member_options() is None

    def fake_get_text(url: str):
        if url.endswith("/enfo/"):
            return dir_html
        if url.endswith("-enfo-ef.index"):
            return idx_lines
        return None

    with mock.patch.object(model, "_get_text", side_effect=fake_get_text):
        hours = model.forecast_hours("20261204", "00")
        assert hours == ["0", "6"]

        sel_all = Selection(hours=["6"], variables=["2t", "t"], levels=["850"], run="00", run_date="20261204")
        urls_all = model.build_urls(sel_all)
        assert len(urls_all) == 3
        assert all(u.endswith("-enfo-ef.grib2") for u, _ in urls_all)

        sel_m1 = Selection(hours=["6"], variables=["2t"], levels=[], run="00", run_date="20261204", members=["1"])
        urls_m1 = model.build_urls(sel_m1)
        assert len(urls_m1) == 1
        assert urls_m1[0][1] == {"Range": "bytes=0-999"}


def test_ecmwf_aifs_ens_cf_and_pf():
    dir_html = """
    <a href="/forecasts/20261204/00z/aifs-ens/0p25/enfo/20261204000000-6h-enfo-cf.index">cf</a>
    <a href="/forecasts/20261204/00z/aifs-ens/0p25/enfo/20261204000000-6h-enfo-pf.index">pf</a>
    <a href="/forecasts/20261204/00z/aifs-ens/0p25/enfo/20261204000000-6h-enfo-ep.index">ep</a>
    """
    cf_idx = json.dumps({"param": "2t", "levtype": "sfc", "type": "cf", "_offset": 0, "_length": 500})
    pf_idx = json.dumps({"param": "2t", "levtype": "sfc", "type": "pf", "number": "1", "_offset": 0, "_length": 600})

    model = ECMWFUSE("AIFS_ENS_0P25")

    def fake_get_text(url: str):
        if url.endswith("/enfo/"):
            return dir_html
        if url.endswith("-cf.index"):
            return cf_idx
        if url.endswith("-pf.index"):
            return pf_idx
        return None

    with mock.patch.object(model, "_get_text", side_effect=fake_get_text):
        sel_cf = Selection(hours=["6"], variables=["2t"], levels=[], run="00", run_date="20261204", members=["cf"])
        urls_cf = model.build_urls(sel_cf)
        assert len(urls_cf) == 1
        assert urls_cf[0][0].endswith("-cf.grib2")

        sel_all = Selection(hours=["6"], variables=["2t"], levels=[], run="00", run_date="20261204")
        urls_all = model.build_urls(sel_all)
        assert len(urls_all) == 2


GEFS_HTML = """
<div class="col_1">
  <span class="selectable"><span>gefs.20261205</span></span>
  <span class="selectable"><span>gefs.20261204</span></span>
</div>
<div class="col_2">
  <span class="selectable"><span>12</span></span>
  <span class="selectable"><span>06</span></span>
</div>
<select id="file_selector">
  <option value="gec00.t12z.pgrb2a.0p50.f000">f000</option>
  <option value="gec00.t12z.pgrb2a.0p50.f003">f003</option>
  <option value="gep01.t12z.pgrb2a.0p50.f006">f006</option>
</select>
"""


def test_gefs_parse_runs_hours_and_urls():
    model = GEFSUSE("0P50", content=GEFS_HTML)
    runs = model.run_options()
    assert list(runs.keys()) == ["20261205", "20261204"]
    assert runs["20261205"] == ["12", "06"]
    assert runs["20261204"] == ["00", "06", "12", "18"]
    assert model.forecast_hours("20261205", "12") == [0, 3]
    assert model.forecast_hours("20261204", "00") == GEFSParse.PRODUCTS["0P50"]["default_hours"]

    sel_all = Selection(
        hours=[0, 3],
        variables=["TMP"],
        levels=["lev_850_mb"],
        run="12",
        run_date="20261205",
        subregion=[50, 30, -10, 20],
    )
    urls_all = model.build_urls(sel_all)
    assert len(urls_all) == 2 * 31
    assert "filter_gefs_atmos_0p50a.pl" in urls_all[0]
    assert "gec00.t12z.pgrb2a.0p50.f000" in urls_all[0]
    assert "var_TMP=on" in urls_all[0]
    assert "lev_850_mb=on" in urls_all[0]
    assert "toplat=50" in urls_all[0] and "bottomlat=30" in urls_all[0]

    sel_avg = Selection(
        hours=[6],
        variables=["APCP"],
        levels=["surface"],
        run="06",
        run_date="20261205",
        members=["geavg"],
    )
    urls_avg = model.build_urls(sel_avg)
    assert len(urls_avg) == 1
    assert "geavg.t06z.pgrb2a.0p50.f006" in urls_avg[0]
    assert "lev_surface=on" in urls_avg[0]


def test_gefs_0p25_url():
    model = GEFSUSE("0P25", content=GEFS_HTML)
    sel = Selection(
        hours=[12],
        variables=["GUST"],
        levels=["lev_surface"],
        run="00",
        run_date="20261205",
        members=["gec00", "gep01"],
    )
    urls = model.build_urls(sel)
    assert len(urls) == 2
    assert "filter_gefs_atmos_0p25s.pl" in urls[0]
    assert "pgrb2sp25" in urls[0]
    assert "gec00.t00z.pgrb2s.0p25.f012" in urls[0]
    assert "gep01.t00z.pgrb2s.0p25.f012" in urls[1]


def _make_nc_bytes(ds: xr.Dataset) -> bytes:
    tmp = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
    path = tmp.name
    tmp.close()
    try:
        ds.to_netcdf(path)
        with open(path, "rb") as fh:
            return fh.read()
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_ukmo_runs_urls_and_netcdf_postprocess():
    runs_xml = """
    <ListBucketResult>
      <CommonPrefixes><Prefix>global-deterministic-10km/20261204T1800Z/</Prefix></CommonPrefixes>
      <CommonPrefixes><Prefix>global-deterministic-10km/20261205T0000Z/</Prefix></CommonPrefixes>
      <CommonPrefixes><Prefix>global-deterministic-10km/20261205T0600Z/</Prefix></CommonPrefixes>
    </ListBucketResult>
    """
    keys_xml = """
    <ListBucketResult>
      <IsTruncated>false</IsTruncated>
      <Contents><Key>global-deterministic-10km/20261205T0000Z/20261205T0000Z-PT0000H00M-temperature_at_screen_level.nc</Key></Contents>
      <Contents><Key>global-deterministic-10km/20261205T0000Z/20261205T0000Z-PT0003H00M-temperature_at_screen_level.nc</Key></Contents>
      <Contents><Key>global-deterministic-10km/20261205T0000Z/20261205T0000Z-PT0000H00M-temperature_on_pressure_levels.nc</Key></Contents>
    </ListBucketResult>
    """

    model = UKMOUSE()
    assert model.default_file_extension == ".nc"

    def fake_get_text(url: str):
        if "delimiter=" in url:
            return runs_xml
        return keys_xml

    with mock.patch.object(model, "_get_text", side_effect=fake_get_text):
        runs = model.run_options()
        assert list(runs.keys()) == ["20261205", "20261204"]
        assert runs["20261205"] == ["00", "06"]
        assert model.forecast_hours("20261205", "00") == ["0", "3"]

        sel = Selection(
            hours=["0", "3"],
            variables=["temperature_at_screen_level", "temperature_on_pressure_levels"],
            levels=["850"],
            run="00",
            run_date="20261205",
            subregion=[20, 0, 10, 30],
        )
        urls = model.build_urls(sel)
        assert len(urls) == 3

    lats = np.array([-10.0, 5.0, 15.0, 25.0])
    lons = np.array([0.0, 15.0, 25.0, 40.0])
    t0 = np.datetime64("2026-12-05T00:00:00")
    t3 = np.datetime64("2026-12-05T03:00:00")

    ds_sfc_0 = xr.Dataset(
        {"air_temperature": (("latitude", "longitude"), np.full((4, 4), 290.0))},
        coords={"latitude": lats, "longitude": lons, "time": t0},
    )
    ds_pl_0 = xr.Dataset(
        {"air_temperature": (("pressure", "latitude", "longitude"), np.full((2, 4, 4), 275.0))},
        coords={"pressure": np.array([85000.0, 50000.0]), "latitude": lats, "longitude": lons, "time": t0},
    )
    ds_sfc_3 = xr.Dataset(
        {"air_temperature": (("latitude", "longitude"), np.full((4, 4), 292.0))},
        coords={"latitude": lats, "longitude": lons, "time": t3},
    )

    merged_chunks = model.postprocess([
        _make_nc_bytes(ds_sfc_0),
        _make_nc_bytes(ds_pl_0),
        _make_nc_bytes(ds_sfc_3),
    ])
    assert len(merged_chunks) == 1
    assert len(merged_chunks[0]) > 0

    tmp_verify = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
    tmp_path = tmp_verify.name
    tmp_verify.close()
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(merged_chunks[0])
        with xr.open_dataset(tmp_path) as out:
            assert "temperature_at_screen_level" in out.data_vars
            assert "temperature_on_pressure_levels" in out.data_vars
            assert out.sizes["time"] == 2
            assert out.sizes["pressure"] == 1
            assert float(out.coords["pressure"].values[0]) == 85000.0
            assert out.sizes["latitude"] == 2
            assert out.sizes["longitude"] == 2
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_ukmo_assemble_files_streams_from_disk(tmp_path):
    keys_xml = """
    <ListBucketResult>
      <IsTruncated>false</IsTruncated>
      <Contents><Key>global-deterministic-10km/20261205T0000Z/20261205T0000Z-PT0000H00M-temperature_at_screen_level.nc</Key></Contents>
      <Contents><Key>global-deterministic-10km/20261205T0000Z/20261205T0000Z-PT0003H00M-temperature_at_screen_level.nc</Key></Contents>
    </ListBucketResult>
    """
    model = UKMOUSE()
    with mock.patch.object(model, "_get_text", return_value=keys_xml):
        sel = Selection(
            hours=["0", "3"],
            variables=["temperature_at_screen_level"],
            levels=[],
            run="00",
            run_date="20261205",
        )
        urls = model.build_urls(sel)
        assert len(urls) == 2

    lats = np.array([10.0, 20.0])
    lons = np.array([30.0, 40.0])
    p0 = tmp_path / "c0.nc"
    p1 = tmp_path / "c1.nc"
    xr.Dataset(
        {"air_temperature": (("latitude", "longitude"), np.full((2, 2), 290.0))},
        coords={"latitude": lats, "longitude": lons, "time": np.datetime64("2026-12-05T00:00:00")},
    ).to_netcdf(p0)
    xr.Dataset(
        {"air_temperature": (("latitude", "longitude"), np.full((2, 2), 292.0))},
        coords={"latitude": lats, "longitude": lons, "time": np.datetime64("2026-12-05T03:00:00")},
    ).to_netcdf(p1)

    out_nc = tmp_path / "merged_ukmo.nc"
    assert model.can_stream_concat() is False
    assert model.assemble_files([p0, p1], out_nc, sel=sel) is True
    assert not p0.exists() and not p1.exists()
    with xr.open_dataset(out_nc) as ds:
        assert "temperature_at_screen_level" in ds.data_vars
        assert ds.sizes["time"] == 2


def test_ukmo_stitched_precipitation_accumulation():
    keys_xml = """
    <ListBucketResult>
      <IsTruncated>false</IsTruncated>
      <Contents><Key>global-deterministic-10km/20261205T0000Z/20261205T0000Z-PT0001H00M-precipitation_accumulation-PT01H.nc</Key></Contents>
      <Contents><Key>global-deterministic-10km/20261205T0000Z/20261205T0000Z-PT0057H00M-precipitation_accumulation-PT03H.nc</Key></Contents>
    </ListBucketResult>
    """
    model = UKMOUSE()
    with mock.patch.object(model, "_get_text", return_value=keys_xml):
        sel = Selection(
            hours=["1", "57"],
            variables=["precipitation_accumulation"],
            levels=[],
            run="00",
            run_date="20261205",
        )
        urls = model.build_urls(sel)
        assert len(urls) == 2
        assert urls[0].endswith("-PT01H.nc")
        assert urls[1].endswith("-PT03H.nc")

    lats = np.array([10.0, 20.0])
    lons = np.array([30.0, 40.0])
    ds1 = xr.Dataset(
        {"precipitation_amount": (("latitude", "longitude"), np.full((2, 2), 2.5))},
        coords={"latitude": lats, "longitude": lons, "time": np.datetime64("2026-12-05T01:00:00")},
    )
    ds2 = xr.Dataset(
        {"precipitation_amount": (("latitude", "longitude"), np.full((2, 2), 5.0))},
        coords={"latitude": lats, "longitude": lons, "time": np.datetime64("2026-12-07T09:00:00")},
    )
    merged = model.postprocess([_make_nc_bytes(ds1), _make_nc_bytes(ds2)])
    tmp_verify = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
    tmp_path = tmp_verify.name
    tmp_verify.close()
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(merged[0])
        with xr.open_dataset(tmp_path) as out:
            assert list(out.data_vars) == ["precipitation_accumulation"]
            assert out.sizes["time"] == 2
            assert float(out["precipitation_accumulation"].sum()) == pytest.approx(30.0)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_formula_supports_hyphenated_and_digit_prefixed_names():
    import sys
    from pathlib import Path

    gui_dir = str(Path(__file__).resolve().parent.parent / "GUI")
    if gui_dir not in sys.path:
        sys.path.insert(0, gui_dir)
    from presets_and_formulas import evaluate_formula

    da1 = xr.DataArray(np.ones((2, 2), dtype=np.float32), dims=("latitude", "longitude"))
    da2 = xr.DataArray(np.full((2, 2), 2.0, dtype=np.float32), dims=("latitude", "longitude"))
    da_t = xr.DataArray(np.full((2, 2), 280.15, dtype=np.float32), dims=("latitude", "longitude"))

    res = evaluate_formula(
        "(precipitation_accumulation-PT01H) + (precipitation_accumulation-PT03H)",
        {
            "precipitation_accumulation-PT01H": da1,
            "precipitation_accumulation-PT03H": da2,
        },
    )
    assert float(res.values[0, 0]) == pytest.approx(3.0)

    res_t = evaluate_formula("2t - 273.15", {"2t": da_t})
    assert float(res_t.values[0, 0]) == pytest.approx(7.0, abs=1e-4)


def test_general_rate_limit_fallback_and_sampled_fetch_sizes():
    import types
    from MetPlot.Downloader import MemoryDownload, misc
    from MetPlot.Downloader.MemoryDownload import Downloader
    from MetPlot.Downloader.RequestHandler import RequestInfo

    MemoryDownload._HOST_COOLDOWN_UNTIL.clear()
    url = "https://example.org/data/file.grib2"
    d = Downloader([url])
    redirect_resp = types.SimpleNamespace(
        headers={},
        history=[types.SimpleNamespace(status_code=302)],
    )
    side = [
        RequestInfo(200, b"<html><body>Rate limit exceeded</body></html>", True, redirect_resp),
        RequestInfo(429, b"", False, types.SimpleNamespace(headers={"Retry-After": "3"}, history=[])),
        RequestInfo(200, b"GRIB_OK", True, None),
    ]
    with mock.patch("time.sleep") as sl, \
            mock.patch.object(d, "SendRequest", side_effect=side) as sr:
        assert d.retrieve_data(url) == b"GRIB_OK"
        assert sr.call_count == 3
        assert sl.call_count >= 2
    MemoryDownload._HOST_COOLDOWN_UNTIL.clear()

    urls = [f"{url}?h={i}" for i in range(10)]
    with mock.patch.object(
        misc.requests,
        "get",
        side_effect=lambda *a, **k: types.SimpleNamespace(headers={"Content-Length": "100"}),
    ) as mg:
        assert misc.fetch_sizes(urls) == 1000
        assert mg.call_count == 2


def test_formula_disambiguates_cf_and_pf_same_var_name():
    import sys
    from pathlib import Path

    gui_dir = str(Path(__file__).resolve().parent.parent / "GUI")
    if gui_dir not in sys.path:
        sys.path.insert(0, gui_dir)
    from plotting_backend import DatasetManager

    lats = np.array([10.0, 20.0])
    lons = np.array([30.0, 40.0])
    ds_cf = xr.Dataset(
        {
            "tp": (
                ("latitude", "longitude"),
                np.full((2, 2), 2.0, dtype=np.float32),
                {"GRIB_typeOfLevel": "surface", "GRIB_dataType": "cf"},
            )
        },
        coords={"latitude": lats, "longitude": lons},
    )
    ds_pf = xr.Dataset(
        {
            "tp": (
                ("number", "latitude", "longitude"),
                np.stack([np.full((2, 2), 4.0), np.full((2, 2), 8.0)]).astype(np.float32),
                {"GRIB_typeOfLevel": "surface", "GRIB_dataType": "pf"},
            )
        },
        coords={"number": np.array([1, 2]), "latitude": lats, "longitude": lons},
    )

    mgr = DatasetManager()
    mgr.datasets = [ds_cf, ds_pf]
    mgr._register_dataarray(0, "surface_cf", "tp", ds_cf["tp"], multi_group=True)
    mgr._register_dataarray(1, "surface_pf", "tp", ds_pf["tp"], multi_group=True)

    meta = mgr.get_metadata()
    assert [v["formula_name"] for v in meta["variables"]] == ["tp1", "tp2"]
    assert meta["variables"][0]["label"].startswith("tp1 — ")
    assert meta["variables"][1]["label"].startswith("tp2 — ")

    key, _ = mgr.add_formula_variable("pf_mean_minus_cf", "mean(tp2, dim='member') - tp1")
    entry = mgr.variables[key]
    out_da = mgr.datasets[entry.ds_index][entry.var_name]
    assert float(out_da.values[0, 0]) == pytest.approx(4.0)


def test_crop_coords_uses_relative_out_name_with_cwd(tmp_path):
    from pathlib import Path
    from MetPlot.Downloader import FileHandler

    src = tmp_path / "mon5.grib2"
    dst = tmp_path / "mon5.grib2.cropped.tmp"
    src.write_bytes(b"GRIB")

    def fake_run(cmd, **kwargs):
        (Path(kwargs["cwd"]) / cmd[-1]).write_bytes(b"CROPPED")

    fake_bin = Path("wgrib2.exe" if FileHandler.sys.platform == "win32" else "wgrib2")
    with mock.patch.object(FileHandler, "_resolve_wgrib2", return_value=fake_bin), \
         mock.patch.object(FileHandler.subprocess, "run", side_effect=fake_run) as run_mock:
        FileHandler.crop_coords(str(src), str(dst), 23, 73, 7, 37)

    cmd = run_mock.call_args.args[0]
    assert ":" not in cmd[-1]
    cwd = Path(run_mock.call_args.kwargs["cwd"])
    assert cwd == tmp_path.resolve()
    if FileHandler.sys.platform == "win32":
        wgrib_dir = str((Path(FileHandler.__file__).parent.parent / "wgrib").resolve())
        assert wgrib_dir in run_mock.call_args.kwargs["env"]["PATH"]
    assert dst.read_bytes() == b"CROPPED"


def test_subset_file_netcdf_and_grib(tmp_path):
    from MetPlot.Downloader import FileHandler

    lats = np.array([-10.0, 10.0, 25.0, 40.0])
    lons = np.array([0.0, 25.0, 50.0, 80.0])
    ds = xr.Dataset(
        {"t2m": (("latitude", "longitude"), np.arange(16, dtype=np.float32).reshape(4, 4))},
        coords={"latitude": lats, "longitude": lons},
    )
    src_nc = tmp_path / "in.nc"
    dst_nc = tmp_path / "out.nc"
    ds.to_netcdf(src_nc)

    saved = FileHandler.subset_file(str(src_nc), str(dst_nc), top=30, bottom=5, left=20, right=60)
    assert saved == str(dst_nc.resolve())
    with xr.open_dataset(dst_nc) as out:
        assert out.sizes["latitude"] == 2
        assert out.sizes["longitude"] == 2

    src_grb = tmp_path / "in.grib2"
    dst_grb = tmp_path / "out.grib2"
    src_grb.write_bytes(b"GRIB")
    with mock.patch.object(FileHandler, "crop_coords") as crop_mock:
        FileHandler.subset_file(str(src_grb), str(dst_grb), top=37, bottom=7, left=23, right=73)
        crop_mock.assert_called_once_with(str(src_grb), str(dst_grb), 23, 73, 7, 37)
