"""UKMO Global 10km (Met Office Atmospheric Model Data) parser via public AWS S3."""

from __future__ import annotations

import datetime as dt
import os
import re
import tempfile
import urllib.parse
from collections import defaultdict

import numpy as np
import xarray as xr

from MetPlot.Downloader.misc import fetch_sizes
from MetPlot.Downloader.Parsers.BaseParse import ModelParse
from MetPlot.Downloader.Parsers.ModelAbstract import Selection, WeatherModel
from MetPlot.Downloader.RequestHandler import RequestClient
from MetPlot.Exceptions.parser_errors import InvalidRun
from MetPlot.utils.coordinates import bbox_percent


_DROP_AUX_VARS = (
    "latitude_bnds",
    "longitude_bnds",
    "latitude_longitude",
    "flag",
    "forecast_period_bnds",
    "time_bnds",
)


class UKMO(ModelParse):
    """Parser for UK Met Office Global Deterministic 10km data on AWS Open Data S3."""

    BUCKET_URL = "https://met-office-atmospheric-model-data.s3.eu-west-2.amazonaws.com"
    PREFIX = "global-deterministic-10km/"
    LOOKBACK_DAYS = 7

    def __init__(self) -> None:
        self.requestclient = RequestClient()
        self._run_key_cache: dict[tuple[str, str], dict[tuple[int, str], str]] = {}

    def _get_text(self, url: str) -> str | None:
        req = self.requestclient.SendRequest("get", url=url, follow_redirects=True)
        if not req.success:
            return None
        return req.response_text.decode("utf-8", errors="ignore") if isinstance(req.response_text, bytes) else req.response_text

    def get_available_runs(self) -> dict[str, list[str]]:
        """Returns {YYYYMMDD: ['00', '06', '12', '18']} ordered newest date first."""
        cutoff = (dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=self.LOOKBACK_DAYS)).strftime("%Y%m%d")
        start_after = f"{self.PREFIX}{cutoff}T0000Z/"
        params = urllib.parse.urlencode(
            {
                "list-type": "2",
                "delimiter": "/",
                "prefix": self.PREFIX,
                "start-after": start_after,
            }
        )
        xml_text = self._get_text(f"{self.BUCKET_URL}/?{params}")
        if not xml_text:
            return {}

        by_date: dict[str, set[str]] = defaultdict(set)
        for prefix in re.findall(r"<Prefix>([^<]+)</Prefix>", xml_text):
            m = re.search(r"/(\d{8})T(\d{2})00Z/$", prefix)
            if m:
                by_date[m.group(1)].add(m.group(2))

        return {
            date_str: sorted(cycles)
            for date_str, cycles in sorted(by_date.items(), key=lambda kv: kv[0], reverse=True)
        }

    def _list_run_keys(self, run_date: str, run: str) -> dict[tuple[int, str], str]:
        """Lists all NetCDF object keys for one UKMO Global run, keyed by (hour, var_name)."""
        f_run = f"{int(run):02d}"
        cache_key = (str(run_date), f_run)
        if cache_key in self._run_key_cache:
            return self._run_key_cache[cache_key]

        run_prefix = f"{self.PREFIX}{run_date}T{f_run}00Z/"
        key_map: dict[tuple[int, str], str] = {}
        token: str | None = None
        pages = 0

        while pages < 20:
            pages += 1
            query: dict[str, str] = {"list-type": "2", "prefix": run_prefix}
            if token:
                query["continuation-token"] = token
            xml_text = self._get_text(f"{self.BUCKET_URL}/?{urllib.parse.urlencode(query)}")
            if not xml_text:
                break

            for raw_key in re.findall(r"<Key>([^<]+)</Key>", xml_text):
                import html as _html

                key = _html.unescape(raw_key)
                fname = key.rsplit("/", 1)[-1]
                m = re.match(r"\d{8}T\d{4}Z-PT(\d{4})H(\d{2})M-(.+)\.nc$", fname)
                if m:
                    key_map[(int(m.group(1)), m.group(3))] = key

            is_truncated = "<IsTruncated>true</IsTruncated>" in xml_text
            m_tok = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml_text)
            if is_truncated and m_tok:
                import html as _html

                token = _html.unescape(m_tok.group(1))
            else:
                break

        if not key_map:
            raise InvalidRun(f"No UKMO Global files found for {run_date} {f_run}z")

        self._run_key_cache[cache_key] = key_map
        return key_map

    def get_forecast_hours(self, run_date: str, run: str) -> list[str]:
        """Returns sorted available forecast hours as strings for the given run."""
        key_map = self._list_run_keys(run_date, run)
        hours = sorted({h for h, _ in key_map})
        return [str(h) for h in hours]

    def create_url(self, *args, **kwargs):
        raise NotImplementedError("Use UKMOUSE.build_urls(sel) for UKMO Global S3 URLs.")


_STITCHED_VARS: dict[str, tuple[str, ...]] = {
    "precipitation_accumulation": (
        "precipitation_accumulation-PT01H",
        "precipitation_accumulation-PT03H",
        "precipitation_accumulation-PT06H",
    ),
    "rainfall_accumulation": (
        "rainfall_accumulation-PT01H",
        "rainfall_accumulation-PT03H",
        "rainfall_accumulation-PT06H",
    ),
}


class UKMOUSE(UKMO, WeatherModel):
    """WeatherModel implementation for UKMO Global 10km (NetCDF output)."""

    default_file_extension: str = ".nc"

    def __init__(self) -> None:
        super().__init__()
        self._last_sel: Selection | None = None
        self._last_url_vars: list[str] = []
        self._sel_url_vars: dict[int, list[str]] = {}

    def run_options(self) -> dict[str, list[str]]:
        return self.get_available_runs()

    def forecast_hours(self, run_date: str, run: str) -> list[str]:
        return self.get_forecast_hours(run_date, run)

    def build_urls(self, sel: Selection) -> list[str]:
        """Builds S3 HTTPS URLs for selected UKMO Global variables and forecast hours."""
        key_map = self._list_run_keys(sel.run_date, sel.run)
        urls: list[str] = []
        url_vars: list[str] = []

        for hour in sel.hours:
            h_int = int(hour)
            for var in sel.variables:
                v_clean = str(var).strip()
                if v_clean in _STITCHED_VARS:
                    for cand in _STITCHED_VARS[v_clean]:
                        key = key_map.get((h_int, cand))
                        if key:
                            urls.append(f"{self.BUCKET_URL}/{key}")
                            url_vars.append(v_clean)
                            break
                else:
                    key = key_map.get((h_int, v_clean))
                    if key:
                        urls.append(f"{self.BUCKET_URL}/{key}")
                        url_vars.append(v_clean)

        self._last_sel = sel
        self._last_url_vars = url_vars
        self._sel_url_vars[id(sel)] = list(url_vars)
        return urls

    def estimate_size(self, urls: list[str], sel: Selection) -> int:
        size = fetch_sizes(urls)
        return int(size * bbox_percent(*sel.subregion)) if sel.subregion else size

    @staticmethod
    def _parse_pressure_levels_pa(levels: list[str]) -> list[float]:
        pa_vals: list[float] = []
        for lv in levels:
            s = str(lv).strip().lower()
            s = s.replace("lev_", "").replace("_mb", "").replace("mb", "").replace("hpa", "").strip()
            try:
                pa_vals.append(float(s) * 100.0)
            except ValueError:
                continue
        return pa_vals

    @staticmethod
    def _crop_dataset(ds: xr.Dataset, subregion: list) -> xr.Dataset:
        from MetPlot.Downloader.FileHandler import _crop_xarray_dataset

        top, bottom, left, right = [float(x) for x in subregion]
        return _crop_xarray_dataset(ds, top, bottom, left, right)

    def _open_chunk_path(self, path: str | os.PathLike[str], catalog_var: str, sel: Selection | None) -> xr.Dataset | None:
        """Open a single downloaded UKMO NetCDF file from disk, subsetting levels and bbox."""
        with xr.open_dataset(str(path)) as raw:
            drop_cols = [c for c in _DROP_AUX_VARS if c in raw.variables]
            ds = raw.drop_vars(drop_cols, errors="ignore")

            data_var_names = [
                name
                for name, da in ds.data_vars.items()
                if "latitude" in da.dims and "longitude" in da.dims
            ]
            if not data_var_names:
                return None

            primary_name = data_var_names[0]
            ds = ds[[primary_name]]

            if sel is not None and sel.levels and "pressure" in ds.dims:
                wanted_pa = self._parse_pressure_levels_pa(sel.levels)
                if wanted_pa:
                    avail_pa = np.asarray(ds.coords["pressure"].values, dtype=float)
                    matched = [
                        float(p)
                        for p in avail_pa
                        if any(abs(float(p) - w) <= 1.0 for w in wanted_pa)
                    ]
                    if matched:
                        ds = ds.sel(pressure=matched)

            if sel is not None and sel.subregion and len(sel.subregion) == 4:
                ds = self._crop_dataset(ds, sel.subregion)

            if "time" in ds.coords and "time" not in ds.dims:
                ds = ds.expand_dims("time")

            if primary_name != catalog_var:
                ds = ds.rename({primary_name: catalog_var})

            return ds.load()

    def _open_chunk_dataset(self, chunk: bytes, catalog_var: str, sel: Selection | None) -> xr.Dataset | None:
        if not chunk:
            return None

        tmp_in = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
        try:
            tmp_in.write(chunk)
            tmp_in.close()
            return self._open_chunk_path(tmp_in.name, catalog_var, sel)
        finally:
            try:
                os.remove(tmp_in.name)
            except OSError:
                pass

    @staticmethod
    def _merge_and_write_netcdf(by_var: dict[str, list[xr.Dataset]], output_path: str | os.PathLike[str]) -> bool:
        """Concatenate per-variable datasets along time, merge them, and write directly to output_path."""
        if not by_var:
            return False

        per_var_merged: list[xr.Dataset] = []
        for dsets in by_var.values():
            if len(dsets) == 1:
                per_var_merged.append(dsets[0])
            else:
                combined = xr.concat(dsets, dim="time")
                if "time" in combined.coords:
                    combined = combined.sortby("time")
                per_var_merged.append(combined)

        merged = (
            per_var_merged[0]
            if len(per_var_merged) == 1
            else xr.merge(per_var_merged, compat="override", join="outer")
        )
        try:
            encoding: dict[str, dict] = {}
            if "time" in merged.coords and np.issubdtype(merged["time"].dtype, np.datetime64):
                merged["time"].encoding.pop("units", None)
                merged["time"].encoding.pop("dtype", None)
                encoding["time"] = {"units": "hours since 1970-01-01T00:00:00", "dtype": "int64"}
            merged.to_netcdf(str(output_path), encoding=encoding or None)
            return True
        finally:
            merged.close()

    def assemble_files(
        self,
        chunk_paths,
        output_path,
        sel: Selection | None = None,
    ) -> bool:
        """Merge downloaded UKMO NetCDF files directly from disk into output_path."""
        active_sel = sel if sel is not None else self._last_sel
        url_vars = (
            self._sel_url_vars.get(id(sel), self._last_url_vars)
            if sel is not None
            else self._last_url_vars
        )
        by_var: dict[str, list[xr.Dataset]] = defaultdict(list)
        try:
            for i, path in enumerate(chunk_paths):
                if not path or not os.path.isfile(path):
                    continue
                catalog_var = url_vars[i] if i < len(url_vars) else f"var_{i}"
                try:
                    ds = self._open_chunk_path(path, catalog_var, active_sel)
                    if ds is not None:
                        by_var[catalog_var].append(ds)
                finally:
                    try:
                        os.remove(path)
                    except OSError:
                        pass
            if not by_var:
                return False
            os.makedirs(os.path.dirname(os.path.abspath(str(output_path))), exist_ok=True)
            return self._merge_and_write_netcdf(by_var, output_path)
        finally:
            for ds_list in by_var.values():
                for ds in ds_list:
                    ds.close()

    def postprocess(self, chunks: list[bytes]) -> list[bytes]:
        """Merges downloaded UKMO NetCDF chunks into a single valid NetCDF byte stream."""
        valid_pairs = [
            (chunk, self._last_url_vars[i] if i < len(self._last_url_vars) else f"var_{i}")
            for i, chunk in enumerate(chunks)
            if chunk
        ]
        if not valid_pairs:
            return []

        by_var: dict[str, list[xr.Dataset]] = defaultdict(list)
        for chunk, catalog_var in valid_pairs:
            ds = self._open_chunk_dataset(chunk, catalog_var, self._last_sel)
            if ds is not None:
                by_var[catalog_var].append(ds)

        if not by_var:
            return []

        tmp_out = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
        tmp_out_path = tmp_out.name
        tmp_out.close()
        try:
            self._merge_and_write_netcdf(by_var, tmp_out_path)
            with open(tmp_out_path, "rb") as fh:
                return [fh.read()]
        finally:
            for ds_list in by_var.values():
                for ds in ds_list:
                    ds.close()
            try:
                os.remove(tmp_out_path)
            except OSError:
                pass
