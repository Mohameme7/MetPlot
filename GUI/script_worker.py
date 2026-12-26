"""Standalone isolated worker process for executing user MetPlot Python scripts.

This module intentionally avoids NiceGUI, Qt, Tk, or webview imports so it can
run identically inside a frozen MetPlot executable (`MetPlot.exe --script-worker`)
or under any external user-configured Python / Conda / venv interpreter.
"""

from __future__ import annotations

import json
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

PROGRESS_PREFIX = "__METPLOT_PROGRESS__:"


def _emit_progress(fraction: float, message: str = "") -> None:
    """Emit a structured progress line consumed by the host ScriptRunner."""
    clamped = max(0.0, min(1.0, float(fraction)))
    payload = json.dumps({"progress": clamped, "message": str(message or "")})
    print(f"{PROGRESS_PREFIX}{payload}", flush=True)


def _find_coord_name(da: xr.DataArray, candidates: tuple[str, ...]) -> str | None:
    """Find the first matching spatial or temporal dimension/coordinate name."""
    for name in candidates:
        if name in da.dims:
            return name
    lower_map = {str(d).lower(): str(d) for d in da.dims}
    for name in candidates:
        if name in lower_map:
            return lower_map[name]
    return None


def _open_job_datasets(job: dict[str, Any]) -> tuple[list[xr.Dataset], list[xr.Dataset]]:
    """Open all datasets described in the job manifest lazily.

    Returns (datasets_by_index, open_handles_to_close).
    """
    sources = job.get("sources") or []
    datasets: list[xr.Dataset] = []
    handles: list[xr.Dataset] = []
    grib_cache: dict[tuple[str, str], list[xr.Dataset]] = {}

    for src in sources:
        kind = str(src.get("kind") or "")
        if kind == "netcdf":
            nc_path = str(src["path"])
            group = src.get("group")
            ds = xr.open_dataset(nc_path, group=group) if group else xr.open_dataset(nc_path)
            datasets.append(ds)
            handles.append(ds)
        elif kind == "grib":
            grib_path = str(src["path"])
            idx_path = str(src.get("idx_path") or "")
            local_idx = int(src.get("local_idx") or 0)
            cache_key = (grib_path, idx_path)
            if cache_key not in grib_cache:
                import cfgrib

                bkw = {"indexpath": idx_path} if idx_path else {"indexpath": ""}
                raw_dsets = cfgrib.open_datasets(grib_path, backend_kwargs=bkw)
                grib_cache[cache_key] = raw_dsets
                handles.extend(raw_dsets)
            dlist = grib_cache[cache_key]
            if 0 <= local_idx < len(dlist):
                datasets.append(dlist[local_idx])
            else:
                datasets.append(xr.Dataset())
        else:
            datasets.append(xr.Dataset())

    return datasets, handles


class ScriptContext:
    """Execution context injected into user scripts as `ctx`."""

    def __init__(
        self,
        datasets: list[xr.Dataset],
        var_records: list[dict[str, Any]],
        uid_map: dict[str, dict[str, Any]],
        params: dict[str, Any],
        meta: dict[str, Any],
    ) -> None:
        self._datasets = datasets
        self._var_records = var_records
        self._uid_map = uid_map
        self.params: dict[str, Any] = dict(params)
        self.meta: dict[str, Any] = dict(meta)
        self._vars_by_key: dict[str, xr.DataArray] = {}
        self._vars_by_name: dict[str, xr.DataArray] = {}
        self._vars_lower: dict[str, xr.DataArray] = {}

        counts: dict[str, int] = {}
        for rec in var_records:
            ds_idx = int(rec["ds_index"])
            vname = str(rec["var_name"])
            key = str(rec["key"])
            if not (0 <= ds_idx < len(datasets)) or vname not in datasets[ds_idx]:
                continue
            da = datasets[ds_idx][vname]
            self._vars_by_key[key] = da
            count = counts.get(vname, 0) + 1
            counts[vname] = count
            if vname not in self._vars_by_name:
                self._vars_by_name[vname] = da
                self._vars_lower[vname.lower()] = da
            numbered = f"{vname}{count}"
            if numbered not in self._vars_by_name:
                self._vars_by_name[numbered] = da
                self._vars_lower[numbered.lower()] = da

    @property
    def datasets(self) -> list[xr.Dataset]:
        """All loaded xarray Datasets in load order."""
        return list(self._datasets)

    @property
    def ds(self) -> xr.Dataset:
        """Primary loaded xarray Dataset (first non-empty dataset)."""
        for d in self._datasets:
            if len(d.data_vars) > 0:
                return d
        return xr.Dataset()

    @property
    def vars(self) -> dict[str, xr.DataArray]:
        """Dictionary mapping variable names (and numbered aliases) to DataArrays."""
        return dict(self._vars_by_name)

    @property
    def variable_names(self) -> list[str]:
        """List of available variable names and keys."""
        return list(self._vars_by_name.keys())

    def get(self, name_or_uid: str) -> xr.DataArray:
        """Resolve a variable key, variable name, or MetPlot Unified ID into an xarray DataArray."""
        target = str(name_or_uid or "").strip()
        if not target:
            raise KeyError("Variable name cannot be empty.")
        if target in self._vars_by_key:
            return self._vars_by_key[target]
        if target in self._vars_by_name:
            return self._vars_by_name[target]
        if target.lower() in self._vars_lower:
            return self._vars_lower[target.lower()]

        uid_spec = self._uid_map.get(target)
        if uid_spec and uid_spec.get("var_key") in self._vars_by_key:
            da = self._vars_by_key[uid_spec["var_key"]]
            dim_indices = uid_spec.get("dim_indices") or {}
            if dim_indices:
                valid_sel = {d: int(i) for d, i in dim_indices.items() if d in da.dims}
                if valid_sel:
                    da = da.isel(valid_sel)
            scale = uid_spec.get("scale")
            offset = uid_spec.get("offset")
            if scale is not None and abs(float(scale) - 1.0) > 1e-12:
                da = da * float(scale)
            if offset is not None and abs(float(offset)) > 1e-12:
                da = da + float(offset)
            return da

        avail = ", ".join(sorted(self._vars_by_name.keys())[:16])
        raise KeyError(f"Variable or Unified ID '{target}' not found. Available: {avail}")

    def progress(self, fraction: float, message: str = "") -> None:
        """Report script execution progress (0.0 to 1.0) back to the MetPlot UI."""
        _emit_progress(fraction, message)

    def log(self, message: str) -> None:
        """Print a message immediately to the MetPlot Script Studio console."""
        print(str(message), flush=True)


def _normalize_outputs(raw_result: Any, default_name: str) -> list[tuple[str, xr.DataArray]]:
    """Normalize a script return value (DataArray, Dataset, or dict) into named DataArrays."""
    items: list[tuple[str, xr.DataArray]] = []
    if isinstance(raw_result, xr.DataArray):
        nm = str(raw_result.name or default_name)
        items.append((nm, raw_result))
    elif isinstance(raw_result, xr.Dataset):
        for vname, da in raw_result.data_vars.items():
            items.append((str(vname), da))
    elif isinstance(raw_result, dict):
        for k, v in raw_result.items():
            if isinstance(v, xr.DataArray):
                items.append((str(k), v))
            else:
                raise TypeError(f"Output dict entry '{k}' must be an xarray.DataArray, got {type(v).__name__}.")
    elif isinstance(raw_result, (list, tuple)):
        for idx, v in enumerate(raw_result):
            if not isinstance(v, xr.DataArray):
                raise TypeError(f"Output item #{idx} must be an xarray.DataArray, got {type(v).__name__}.")
            nm = str(v.name or f"{default_name}_{idx + 1}")
            items.append((nm, v))
    else:
        raise TypeError(
            "Script must return an xarray.DataArray, xarray.Dataset, or dict[str, DataArray] "
            f"(got {type(raw_result).__name__})."
        )

    if not items:
        raise ValueError("Script returned no gridded DataArrays.")

    cleaned: list[tuple[str, xr.DataArray]] = []
    seen: set[str] = set()
    for raw_name, da in items:
        lat_d = _find_coord_name(da, ("latitude", "lat", "y"))
        lon_d = _find_coord_name(da, ("longitude", "lon", "x"))
        if not lat_d or not lon_d:
            raise ValueError(
                f"Output variable '{raw_name}' is missing latitude/longitude dimensions (dims={list(da.dims)})."
            )
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw_name).strip()).strip("_") or "script_var"
        base = safe
        n = 2
        while safe in seen:
            safe = f"{base}_{n}"
            n += 1
        seen.add(safe)
        out_da = da.astype(np.float32).rename(safe)
        cleaned.append((safe, out_da))
    return cleaned


def _sanitize_dataset_for_netcdf(ds: xr.Dataset) -> xr.Dataset:
    """Drop non-serializable attributes and coerce incompatible dtypes before NetCDF export."""
    clean = ds.copy()
    for name in list(clean.data_vars) + list(clean.coords):
        attrs = dict(clean[name].attrs)
        safe_attrs: dict[str, Any] = {}
        for ak, av in attrs.items():
            if isinstance(av, (str, int, float, np.integer, np.floating)):
                safe_attrs[str(ak)] = av
            elif isinstance(av, bool):
                safe_attrs[str(ak)] = int(av)
            elif isinstance(av, (list, tuple)) and all(isinstance(x, (int, float, np.number)) for x in av):
                safe_attrs[str(ak)] = np.asarray(av)
        clean[name].attrs = safe_attrs
    clean.attrs = {
        str(k): v
        for k, v in clean.attrs.items()
        if isinstance(v, (str, int, float, np.integer, np.floating))
    }
    return clean


def execute_job(job_path: str | Path) -> int:
    """Execute a MetPlot script job described by job_path and write result.json + output.nc."""
    jp = Path(job_path)
    job = json.loads(jp.read_text(encoding="utf-8"))
    out_nc = Path(job["output_nc"])
    result_json = Path(job["result_json"])
    script_path = Path(job["script_path"])
    default_name = str(job.get("default_name") or "script_var")

    handles: list[xr.Dataset] = []
    try:
        _emit_progress(0.05, "Loading dataset handles...")
        datasets, handles = _open_job_datasets(job)
        ctx = ScriptContext(
            datasets=datasets,
            var_records=job.get("variables") or [],
            uid_map=job.get("uid_map") or {},
            params=job.get("params") or {},
            meta=job.get("meta") or {},
        )

        code = script_path.read_text(encoding="utf-8")
        compiled = compile(code, str(script_path), "exec")
        namespace: dict[str, Any] = {
            "__name__": "__metplot_script__",
            "__file__": str(script_path),
            "np": np,
            "xr": xr,
            "ctx": ctx,
            "ds": ctx.ds,
            "vars": ctx.vars,
            "params": ctx.params,
        }

        _emit_progress(0.15, "Running script...")
        exec(compiled, namespace)

        if callable(namespace.get("compute")):
            raw_result = namespace["compute"](ctx)
        elif "result" in namespace:
            raw_result = namespace["result"]
        elif "output" in namespace:
            raw_result = namespace["output"]
        else:
            raise ValueError(
                "Script must define `def compute(ctx): ...` returning a DataArray/Dataset/dict, "
                "or assign a top-level `result = ...` DataArray."
            )

        _emit_progress(0.85, "Saving computed variables to NetCDF...")
        outputs = _normalize_outputs(raw_result, default_name)

        merged_dict: dict[str, xr.DataArray] = {}
        vars_meta: list[dict[str, Any]] = []
        for vname, da in outputs:
            merged_dict[vname] = da
            style_hint = {}
            for sk in ("cmap", "vmin", "vmax"):
                if sk in da.attrs:
                    style_hint[sk] = da.attrs[sk]
            vars_meta.append(
                {
                    "name": vname,
                    "long_name": str(da.attrs.get("long_name") or vname),
                    "units": str(da.attrs.get("units") or ""),
                    "dims": [str(d) for d in da.dims],
                    "shape": [int(s) for s in da.shape],
                    "style": style_hint,
                }
            )

        out_ds = _sanitize_dataset_for_netcdf(xr.Dataset(merged_dict))
        out_nc.parent.mkdir(parents=True, exist_ok=True)
        encoding: dict[str, dict[str, Any]] = {}
        for vn, da in out_ds.data_vars.items():
            lat_d = _find_coord_name(da, ("latitude", "lat", "y"))
            lon_d = _find_coord_name(da, ("longitude", "lon", "x"))
            var_enc: dict[str, Any] = {"zlib": False, "dtype": "float32"}
            if da.ndim >= 3 and lat_d and lon_d and tuple(da.dims[-2:]) not in ((lat_d, lon_d), (lon_d, lat_d)):
                var_enc["chunksizes"] = tuple(
                    int(da.sizes[d]) if d in (lat_d, lon_d) else 1 for d in da.dims
                )
            encoding[str(vn)] = var_enc
        try:
            out_ds.to_netcdf(str(out_nc), engine="netcdf4", encoding=encoding)
        except Exception:
            out_ds.to_netcdf(str(out_nc))

        _emit_progress(1.0, "Complete")
        result_json.write_text(
            json.dumps(
                {
                    "ok": True,
                    "output_nc": str(out_nc),
                    "variables": vars_meta,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return 0
    except Exception as exc:
        tb = traceback.format_exc()
        sys.stderr.write(tb + "\n")
        sys.stderr.flush()
        result_json.parent.mkdir(parents=True, exist_ok=True)
        result_json.write_text(
            json.dumps(
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": tb,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return 1
    finally:
        for h in handles:
            try:
                h.close()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for both `--script-worker <job.json>` and direct invocation."""
    args = list(sys.argv[1:] if argv is None else argv)
    if "--script-worker" in args:
        idx = args.index("--script-worker")
        if idx + 1 >= len(args):
            sys.stderr.write("Missing job.json path after --script-worker\n")
            return 2
        job_file = args[idx + 1]
    elif args:
        job_file = args[0]
    else:
        sys.stderr.write("Usage: script_worker.py <job.json>\n")
        return 2
    return execute_job(job_file)


if __name__ == "__main__":
    sys.exit(main())
