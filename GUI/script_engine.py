"""Host-side Python Script Engine, Template Library, Interpreter Discovery, and Subprocess Runner."""

from __future__ import annotations

import ast
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

SCRIPTS_DIR = Path.home() / ".metplot_cache" / "scripts"
SCRIPT_JOBS_DIR = Path.home() / ".metplot_cache" / "script_jobs"
PROGRESS_PREFIX = "__METPLOT_PROGRESS__:"

BUILTIN_SCRIPT_TEMPLATES: dict[str, str] = {
    "Relative Vorticity (Spherical)": '''"""Compute spherical relative vorticity (dv/dx - du/dy) in 10^-5 s^-1."""

import numpy as np
import xarray as xr

META = {
    "name": "Relative Vorticity (1e-5 s^-1)",
    "description": "Computes horizontal relative vorticity on a spherical lat/lon grid from U and V wind.",
}

PARAMS = {
    "u_var": {"type": "var", "default": "u500", "label": "U-Wind Variable"},
    "v_var": {"type": "var", "default": "v500", "label": "V-Wind Variable"},
}


def compute(ctx):
    u = ctx.get(ctx.params["u_var"])
    v = ctx.get(ctx.params["v_var"])
    lat_dim = next(d for d in ("latitude", "lat", "y") if d in u.dims)
    lon_dim = next(d for d in ("longitude", "lon", "x") if d in u.dims)

    u = u.sortby(lat_dim).sortby(lon_dim)
    v = v.sortby(lat_dim).sortby(lon_dim)

    lats_rad = np.deg2rad(u[lat_dim].values.astype(np.float64))
    lons_rad = np.deg2rad(u[lon_dim].values.astype(np.float64))
    r_earth = 6_371_000.0

    ctx.progress(0.4, "Differentiating U and V on sphere...")
    lat_ax = u.dims.index(lat_dim)
    lon_ax = u.dims.index(lon_dim)

    cos_lat = np.clip(np.cos(lats_rad), 0.05, 1.0)
    cos_shape = [1] * u.ndim
    cos_shape[lat_ax] = len(cos_lat)
    cos_b = cos_lat.reshape(cos_shape)

    dv_dlon = np.gradient(v.values.astype(np.float64), lons_rad, axis=lon_ax)
    du_cos_dlat = np.gradient(u.values.astype(np.float64) * cos_b, lats_rad, axis=lat_ax)

    vort = (dv_dlon - du_cos_dlat) / (r_earth * cos_b) * 1e5
    return xr.DataArray(
        vort.astype(np.float32),
        dims=u.dims,
        coords=u.coords,
        name="rel_vorticity_1e5",
        attrs={"long_name": "Relative Vorticity", "units": "1e-5 s^-1"},
    )
''',
    "Spatial Gaussian Smoothing & Anomaly": '''"""Split any field into smooth synoptic background and mesoscale anomaly."""

import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter

META = {
    "name": "Gaussian Smooth & High-Pass Anomaly",
    "description": "Applies a 2D Gaussian filter to separate smooth background flow from localized perturbations.",
}

PARAMS = {
    "var": {"type": "var", "default": "gh500", "label": "Input Variable"},
    "sigma": {"type": "float", "default": 4.0, "min": 0.5, "max": 30.0, "step": 0.5, "label": "Gaussian Sigma (grid pts)"},
}


def compute(ctx):
    da = ctx.get(ctx.params["var"])
    lat_dim = next(d for d in ("latitude", "lat", "y") if d in da.dims)
    lon_dim = next(d for d in ("longitude", "lon", "x") if d in da.dims)
    sigma = float(ctx.params["sigma"])

    arr = np.asarray(da.values, dtype=np.float64)
    sigmas = [sigma if d in (lat_dim, lon_dim) else 0.0 for d in da.dims]
    ctx.progress(0.5, f"Applying 2D Gaussian filter (sigma={sigma})...")

    nan_mask = ~np.isfinite(arr)
    filled = np.where(nan_mask, 0.0, arr)
    weights = gaussian_filter((~nan_mask).astype(np.float64), sigma=sigmas, mode="nearest")
    smooth = gaussian_filter(filled, sigma=sigmas, mode="nearest") / np.maximum(weights, 1e-9)
    smooth[nan_mask] = np.nan
    anom = arr - smooth

    base = str(da.name or "field")
    units = str(da.attrs.get("units") or "")
    return {
        f"{base}_hp_anom": xr.DataArray(
            anom.astype(np.float32),
            dims=da.dims,
            coords=da.coords,
            attrs={"long_name": f"{base} High-Pass Anomaly (sigma={sigma})", "units": units},
        ),
        f"{base}_smooth": xr.DataArray(
            smooth.astype(np.float32),
            dims=da.dims,
            coords=da.coords,
            attrs={"long_name": f"{base} Gaussian Smooth (sigma={sigma})", "units": units},
        ),
    }
''',
    "Blank Starter Script": '''"""Custom MetPlot Python Script.

Available inside compute(ctx):
  ctx.get("gh500")          -> xarray.DataArray (var name or Unified ID)
  ctx.vars                  -> dict of all loaded variables {name: DataArray}
  ctx.ds                    -> primary xarray.Dataset
  ctx.params                -> dict of parameter values declared in PARAMS
  ctx.progress(0.5, "...")  -> update MetPlot progress bar

Return an xarray.DataArray, xarray.Dataset, or dict[str, DataArray].
"""

import numpy as np
import xarray as xr

META = {
    "name": "My Custom Variable",
    "description": "Describe what this script computes.",
}

PARAMS = {
    "var": {"type": "var", "default": "gh500", "label": "Variable"},
    "scale": {"type": "float", "default": 1.0, "label": "Scale Factor"},
}


def compute(ctx):
    da = ctx.get(ctx.params["var"])
    out = da * float(ctx.params["scale"])
    ctx.log(f"Computed {da.name} with shape {out.shape}")
    return out.rename("custom_output")
''',
}


def parse_script_metadata(code: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Safely extract META and PARAMS dicts from script source using AST without executing code."""
    meta: dict[str, Any] = {}
    params: dict[str, dict[str, Any]] = {}
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return meta, params

    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            if target.id == "META":
                try:
                    val = ast.literal_eval(node.value)
                    if isinstance(val, dict):
                        meta = dict(val)
                except Exception:
                    pass
            elif target.id == "PARAMS":
                try:
                    val = ast.literal_eval(node.value)
                    if isinstance(val, dict):
                        cleaned: dict[str, dict[str, Any]] = {}
                        for pk, pv in val.items():
                            if isinstance(pv, dict):
                                cleaned[str(pk)] = dict(pv)
                            else:
                                cleaned[str(pk)] = {"default": pv, "label": str(pk)}
                        params = cleaned
                except Exception:
                    pass
    return meta, params


def coerce_param_values(
    param_defs: dict[str, dict[str, Any]],
    raw_values: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Coerce UI-provided parameter values against declared PARAMS schema."""
    raw = raw_values or {}
    out: dict[str, Any] = {}
    for key, spec in param_defs.items():
        ptype = str(spec.get("type") or "").lower()
        val = raw.get(key, spec.get("default"))
        if ptype == "int":
            try:
                out[key] = int(round(float(val)))
            except (TypeError, ValueError):
                out[key] = int(spec.get("default", 0))
        elif ptype == "float":
            try:
                out[key] = float(val)
            except (TypeError, ValueError):
                out[key] = float(spec.get("default", 0.0))
        elif ptype == "bool":
            out[key] = bool(val)
        else:
            out[key] = "" if val is None else str(val)
    return out


class ScriptLibrary:
    """Manages built-in templates and persisted user `.py` scripts in `~/.metplot_cache/scripts/`."""

    def __init__(self, scripts_dir: Path = SCRIPTS_DIR) -> None:
        self.scripts_dir = Path(scripts_dir)

    @staticmethod
    def _safe_stem(name: str) -> str:
        cleaned = re.sub(r"[^A-Za-z0-9_\-\s]+", "", (name or "").strip()).strip()
        cleaned = re.sub(r"\s+", "_", cleaned)
        return cleaned or "custom_script"

    def list_builtin_names(self) -> list[str]:
        """Return ordered built-in template names."""
        return list(BUILTIN_SCRIPT_TEMPLATES.keys())

    def list_user_scripts(self) -> list[dict[str, str]]:
        """Return saved user scripts sorted by name."""
        if not self.scripts_dir.is_dir():
            return []
        entries: list[dict[str, str]] = []
        for path in sorted(self.scripts_dir.glob("*.py"), key=lambda p: p.name.lower()):
            try:
                code = path.read_text(encoding="utf-8")
                meta, _ = parse_script_metadata(code)
                display = str(meta.get("name") or path.stem)
            except Exception:
                display = path.stem
            entries.append({"id": f"user:{path.stem}", "name": display, "stem": path.stem, "path": str(path)})
        return entries

    def load_script(self, script_id: str) -> tuple[str, str, bool]:
        """Load a built-in or user script returning (display_name, code, is_builtin)."""
        if script_id.startswith("builtin:"):
            name = script_id[len("builtin:") :]
            if name not in BUILTIN_SCRIPT_TEMPLATES:
                raise KeyError(f"Unknown built-in script: {name}")
            return name, BUILTIN_SCRIPT_TEMPLATES[name], True
        if script_id.startswith("user:"):
            stem = script_id[len("user:") :]
            path = self.scripts_dir / f"{stem}.py"
            if not path.is_file():
                raise FileNotFoundError(f"User script not found: {path}")
            code = path.read_text(encoding="utf-8")
            meta, _ = parse_script_metadata(code)
            return str(meta.get("name") or stem), code, False
        if script_id in BUILTIN_SCRIPT_TEMPLATES:
            return script_id, BUILTIN_SCRIPT_TEMPLATES[script_id], True
        raise KeyError(f"Unknown script id: {script_id}")

    def save_user_script(self, name: str, code: str) -> tuple[str, Path]:
        """Persist a user script into `~/.metplot_cache/scripts/<stem>.py`."""
        stem = self._safe_stem(name)
        self.scripts_dir.mkdir(parents=True, exist_ok=True)
        target = self.scripts_dir / f"{stem}.py"
        target.write_text(code, encoding="utf-8")
        return f"user:{stem}", target

    def delete_user_script(self, script_id: str) -> bool:
        """Delete a persisted user script by id (`user:<stem>`)."""
        if not script_id.startswith("user:"):
            return False
        stem = script_id[len("user:") :]
        path = self.scripts_dir / f"{stem}.py"
        if path.is_file():
            path.unlink()
            return True
        return False


def _worker_script_path() -> Path:
    """Resolve the on-disk path of GUI/script_worker.py in both dev and frozen builds."""
    candidates = [
        Path(__file__).resolve().parent / "script_worker.py",
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.insert(0, Path(meipass) / "script_worker.py")
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def discover_python_interpreters(custom_path: str | None = None) -> list[dict[str, str]]:
    """Discover the built-in MetPlot interpreter plus local Conda/venv Python executables."""
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    mode_tag = "Frozen" if getattr(sys, "frozen", False) else "Current"
    interpreters: list[dict[str, str]] = [
        {
            "id": "builtin",
            "label": f"Built-in MetPlot Python {py_ver} ({mode_tag})",
            "path": "builtin",
        }
    ]

    seen: set[str] = set()

    def _add(path: Path, label: str) -> None:
        if not path.is_file():
            return
        try:
            resolved = str(path.resolve())
        except Exception:
            resolved = str(path)
        norm = resolved.lower() if os.name == "nt" else resolved
        if norm in seen:
            return
        seen.add(norm)
        interpreters.append({"id": resolved, "label": label, "path": resolved})

    if custom_path and custom_path.strip() and custom_path.strip() != "builtin":
        cp = Path(custom_path.strip())
        _add(cp, f"Custom: {cp.parent.parent.name if cp.parent.name.lower() in ('scripts', 'bin') else cp.parent.name} ({cp.name})")

    exe_rel = Path("python.exe") if os.name == "nt" else Path("bin/python")
    venv_rel = Path("Scripts/python.exe") if os.name == "nt" else Path("bin/python")

    home = Path.home()
    for base_name in ("miniconda3", "anaconda3", "miniforge3", "mambaforge"):
        root = home / base_name
        if not root.is_dir():
            continue
        _add(root / exe_rel, f"Conda base ({base_name})")
        envs_dir = root / "envs"
        if envs_dir.is_dir():
            for env_dir in sorted(envs_dir.iterdir(), key=lambda p: p.name.lower()):
                if env_dir.is_dir():
                    _add(env_dir / exe_rel, f"Conda env: {env_dir.name}")

    for venv_name in (".venv", "venv"):
        vdir = Path.cwd() / venv_name
        if vdir.is_dir():
            _add(vdir / venv_rel, f"Workspace {venv_name}")

    which_py = shutil.which("python") or shutil.which("python3")
    if which_py:
        wp = Path(which_py)
        if "windowsapps" not in str(wp).lower():
            _add(wp, f"System PATH ({wp.name})")

    return interpreters


_CAPABILITY_CACHE: dict[str, dict[str, bool]] = {}


def probe_interpreter_capabilities(interpreter: str) -> dict[str, bool]:
    """Check whether an interpreter has xarray, netCDF4, and cfgrib available."""
    if not interpreter or interpreter == "builtin":
        return {"ok": True, "xarray": True, "netCDF4": True, "cfgrib": True}
    key = interpreter.lower() if os.name == "nt" else interpreter
    if key in _CAPABILITY_CACHE:
        return dict(_CAPABILITY_CACHE[key])

    code = (
        "import importlib.util, json; "
        "mods = ('xarray', 'netCDF4', 'cfgrib', 'scipy'); "
        "print(json.dumps({m: importlib.util.find_spec(m) is not None for m in mods}))"
    )
    try:
        proc = subprocess.run(
            [interpreter, "-c", code],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            caps = {"ok": True, **{k: bool(v) for k, v in data.items()}}
            _CAPABILITY_CACHE[key] = caps
            return dict(caps)
    except Exception as exc:
        logger.warning("Failed to probe interpreter %s: %s", interpreter, exc)

    return {"ok": False, "xarray": False, "netCDF4": False, "cfgrib": False}


@dataclass
class ScriptRunResult:
    """Result returned by ScriptRunner after executing a user script."""

    ok: bool
    output_nc: str | None = None
    variables: list[dict[str, Any]] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    error: str = ""
    traceback_text: str = ""
    cancelled: bool = False
    duration_sec: float = 0.0


class ScriptRunner:
    """Executes user Python scripts in a killable isolated subprocess with live progress & logs."""

    def __init__(self, jobs_dir: Path = SCRIPT_JOBS_DIR) -> None:
        self.jobs_dir = Path(jobs_dir)
        self._lock = threading.Lock()
        self._active_proc: subprocess.Popen[str] | None = None
        self._cancel_requested: bool = False

    def cleanup_old_jobs(self, keep_latest: int = 8) -> None:
        """Prune old temporary job directories while preserving recent outputs."""
        if not self.jobs_dir.is_dir():
            return
        dirs = [p for p in self.jobs_dir.iterdir() if p.is_dir()]
        dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in dirs[keep_latest:]:
            shutil.rmtree(stale, ignore_errors=True)

    def cancel(self) -> bool:
        """Terminate the currently running script worker process if any."""
        with self._lock:
            self._cancel_requested = True
            proc = self._active_proc
        if proc is None or proc.poll() is not None:
            return False
        try:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        except Exception:
            pass
        return True

    def _build_command(self, interpreter: str, job_json: Path) -> list[str]:
        """Build the worker subprocess command for built-in (dev or frozen) or external Python."""
        if not interpreter or interpreter == "builtin":
            if getattr(sys, "frozen", False):
                return [sys.executable, "--script-worker", str(job_json)]
            return [sys.executable, str(_worker_script_path()), str(job_json)]
        return [interpreter, str(_worker_script_path()), str(job_json)]

    def run_script(
        self,
        code: str,
        dataset_mgr: Any,
        preset_store: Any = None,
        params: dict[str, Any] | None = None,
        default_name: str = "script_var",
        interpreter: str = "builtin",
        meta_context: dict[str, Any] | None = None,
        on_log: Callable[[str], None] | None = None,
        on_progress: Callable[[float, str], None] | None = None,
        timeout_sec: float | None = None,
    ) -> ScriptRunResult:
        """Run user Python code against DatasetManager in a subprocess and return ScriptRunResult."""
        t0 = time.monotonic()
        self.cleanup_old_jobs(keep_latest=8)
        job_id = f"job_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        script_path = job_dir / "user_script.py"
        job_json = job_dir / "job.json"
        output_nc = job_dir / "output.nc"
        result_json = job_dir / "result.json"

        script_path.write_text(code, encoding="utf-8")

        need_nc_fallback = False
        if interpreter and interpreter != "builtin":
            caps = probe_interpreter_capabilities(interpreter)
            if not caps.get("ok"):
                return ScriptRunResult(
                    ok=False,
                    error=f"Selected Python interpreter failed to run: {interpreter}",
                    duration_sec=time.monotonic() - t0,
                )
            if not caps.get("xarray"):
                return ScriptRunResult(
                    ok=False,
                    error=f"Selected Python interpreter does not have xarray installed: {interpreter}",
                    duration_sec=time.monotonic() - t0,
                )
            need_nc_fallback = not caps.get("cfgrib", False)

        if on_progress:
            on_progress(0.02, "Preparing dataset inputs...")

        manifest = dataset_mgr.build_script_job_inputs(
            job_dir=job_dir,
            preset_store=preset_store,
            need_netcdf_fallback=need_nc_fallback,
        )

        _, param_defs = parse_script_metadata(code)
        coerced_params = coerce_param_values(param_defs, params)
        for k, v in (params or {}).items():
            if k not in coerced_params:
                coerced_params[k] = v

        job_payload = {
            "script_path": str(script_path),
            "output_nc": str(output_nc),
            "result_json": str(result_json),
            "default_name": default_name,
            "sources": manifest["sources"],
            "variables": manifest["variables"],
            "uid_map": manifest["uid_map"],
            "params": coerced_params,
            "meta": {
                "file_path": manifest.get("file_path") or "",
                **(meta_context or {}),
            },
        }
        job_json.write_text(json.dumps(job_payload, indent=2), encoding="utf-8")

        cmd = self._build_command(interpreter, job_json)
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        logs: list[str] = []
        with self._lock:
            self._cancel_requested = False

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        with self._lock:
            self._active_proc = proc

        timer: threading.Timer | None = None
        timed_out = {"flag": False}

        def _on_timeout() -> None:
            timed_out["flag"] = True
            self.cancel()

        if timeout_sec and timeout_sec > 0:
            timer = threading.Timer(float(timeout_sec), _on_timeout)
            timer.daemon = True
            timer.start()

        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                if line.startswith(PROGRESS_PREFIX):
                    try:
                        pdata = json.loads(line[len(PROGRESS_PREFIX) :])
                        if on_progress:
                            on_progress(float(pdata.get("progress", 0.0)), str(pdata.get("message", "")))
                    except Exception:
                        pass
                else:
                    logs.append(line)
                    if on_log:
                        on_log(line)
            proc.wait()
        finally:
            if timer is not None:
                timer.cancel()
            with self._lock:
                self._active_proc = None
                was_cancelled = self._cancel_requested

        elapsed = time.monotonic() - t0

        if timed_out["flag"]:
            return ScriptRunResult(
                ok=False,
                logs=logs,
                error=f"Script timed out after {timeout_sec:.0f}s.",
                cancelled=True,
                duration_sec=elapsed,
            )

        if was_cancelled:
            return ScriptRunResult(
                ok=False,
                logs=logs,
                error="Script execution cancelled by user.",
                cancelled=True,
                duration_sec=elapsed,
            )

        if result_json.is_file():
            try:
                res = json.loads(result_json.read_text(encoding="utf-8"))
                if res.get("ok"):
                    return ScriptRunResult(
                        ok=True,
                        output_nc=str(res.get("output_nc") or output_nc),
                        variables=list(res.get("variables") or []),
                        logs=logs,
                        duration_sec=elapsed,
                    )
                return ScriptRunResult(
                    ok=False,
                    logs=logs,
                    error=str(res.get("error") or "Script failed."),
                    traceback_text=str(res.get("traceback") or ""),
                    duration_sec=elapsed,
                )
            except Exception as exc:
                return ScriptRunResult(
                    ok=False,
                    logs=logs,
                    error=f"Failed to read script result manifest: {exc}",
                    duration_sec=elapsed,
                )

        tail = "\n".join(logs[-12:]) if logs else f"Worker exited with code {proc.returncode}."
        return ScriptRunResult(
            ok=False,
            logs=logs,
            error=f"Script worker exited abnormally (code {proc.returncode}).",
            traceback_text=tail,
            duration_sec=elapsed,
        )
