import bz2
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path


def stream_append_file(
    src_path: str | Path,
    dst_fh,
    *,
    decompress_bz2: bool = False,
    buf_size: int = 1024 * 1024,
) -> int:
    """Stream bytes from src_path into an open binary file handle, optionally decompressing bz2."""
    written = 0
    with open(src_path, "rb") as src_fh:
        first = src_fh.read(buf_size)
        if not first:
            return 0
        if decompress_bz2 and first.startswith(b"BZh"):
            decompressor = bz2.BZ2Decompressor()
            out = decompressor.decompress(first)
            if out:
                dst_fh.write(out)
                written += len(out)
            while True:
                block = src_fh.read(buf_size)
                if not block:
                    break
                out = decompressor.decompress(block)
                if out:
                    dst_fh.write(out)
                    written += len(out)
        else:
            dst_fh.write(first)
            written += len(first)
            while True:
                block = src_fh.read(buf_size)
                if not block:
                    break
                dst_fh.write(block)
                written += len(block)
    return written


class GribCreation:
    def __init__(self, Data, FileName: str):
        self.Data = Data
        self.FileName = FileName
        self.merge_grib_files()

    def merge_grib_files(self) -> str:
        """Merge multiple GRIB byte chunks directly into one GRIB file."""
        with open(self.FileName, "wb") as outfile:
            for grib_content in self.Data:
                if grib_content:
                    outfile.write(grib_content)
        return self.FileName

    @staticmethod
    def merge_files(
        paths: list[str | Path | None],
        filename: str | Path,
        *,
        decompress_bz2: bool = False,
        unlink_sources: bool = False,
        buf_size: int = 1024 * 1024,
    ) -> str:
        """Stream-concatenate downloaded chunk files on disk into one output file."""
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as outfile:
            for item in paths:
                if not item:
                    continue
                src = Path(item)
                if not src.is_file():
                    continue
                try:
                    stream_append_file(src, outfile, decompress_bz2=decompress_bz2, buf_size=buf_size)
                finally:
                    if unlink_sources:
                        try:
                            src.unlink()
                        except OSError:
                            pass
        return str(out_path)


def _resolve_wgrib2(base_dir: Path) -> Path:
    """Locate a usable wgrib2 binary for the current platform and architecture."""
    if sys.platform == "win32":
        bundled = base_dir / "wgrib2.exe"
        if bundled.is_file():
            return bundled
    else:
        system_bin = shutil.which("wgrib2")
        if system_bin:
            return Path(system_bin)
        bundled = base_dir / "wgrib2"
        is_linux_x64 = sys.platform.startswith("linux") and platform.machine().lower() in ("x86_64", "amd64")
        if is_linux_x64 and bundled.is_file() and os.access(bundled, os.X_OK):
            return bundled
    raise FileNotFoundError(
        "wgrib2 executable not found. Install wgrib2 on PATH (e.g. via conda-forge, apt, or Homebrew) "
        "to crop GRIB2 files on this platform."
    )


def crop_coords(input_file, output_file, lon_min, lon_max, lat_min, lat_max):
    """Spatially crop a GRIB2 file with wgrib2 (-small_grib lonW:lonE latS:latN)."""
    base_dir = Path(__file__).parent.parent / "wgrib"
    wgrib2_path = _resolve_wgrib2(base_dir)

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["GOMP_SPINCOUNT"] = "0"
    if sys.platform == "win32":
        wgrib_str = str(base_dir.resolve())
        cur_path = env.get("PATH", "")
        if wgrib_str not in cur_path.split(os.pathsep):
            env["PATH"] = f"{wgrib_str}{os.pathsep}{cur_path}" if cur_path else wgrib_str
    run_kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.PIPE,
        "env": env,
        "check": True,
    }
    if sys.platform == "win32":
        run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    out_path = Path(output_file)
    if out_path.parent != Path(".") or ":" in str(output_file):
        in_arg = str(Path(input_file).resolve())
        tmp_name = f".crop_{uuid.uuid4().hex}.grib2"
        out_dir = out_path.parent.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        work_dir = out_dir if os.access(out_dir, os.W_OK) else Path(tempfile.gettempdir())
        tmp_path = work_dir / tmp_name
        cmd = [
            str(wgrib2_path),
            in_arg,
            "-small_grib", f"{lon_min}:{lon_max}", f"{lat_min}:{lat_max}",
            tmp_name,
        ]
        try:
            subprocess.run(cmd, cwd=str(work_dir), **run_kwargs)
            if tmp_path.exists():
                shutil.move(str(tmp_path), str(out_path.resolve()))
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    else:
        cmd = [
            str(wgrib2_path),
            str(input_file),
            "-small_grib", f"{lon_min}:{lon_max}", f"{lat_min}:{lat_max}",
            str(output_file),
        ]
        subprocess.run(cmd, **run_kwargs)


def _crop_xarray_dataset(ds, top: float, bottom: float, left: float, right: float):
    """Spatially subset an xarray Dataset to [top, bottom, left, right], handling 0..360 and antimeridian."""
    import numpy as np

    lat_lo, lat_hi = min(float(bottom), float(top)), max(float(bottom), float(top))
    lon_left, lon_right = float(left), float(right)

    lat_name = next((c for c in ("latitude", "lat") if c in ds.coords), None)
    lon_name = next((c for c in ("longitude", "lon") if c in ds.coords), None)

    if lat_name is not None:
        lats = np.asarray(ds.coords[lat_name].values, dtype=float)
        if lats.ndim == 1 and lats.size >= 2:
            if lats[0] > lats[-1]:
                ds = ds.sel({lat_name: slice(lat_hi, lat_lo)})
            else:
                ds = ds.sel({lat_name: slice(lat_lo, lat_hi)})

    if lon_name is not None:
        lons = np.asarray(ds.coords[lon_name].values, dtype=float)
        if lons.ndim == 1 and lons.size >= 2:
            span = (lon_right - lon_left) if lon_right >= lon_left else ((360.0 - lon_left) + lon_right)
            if span >= 359.5:
                return ds
            lon_min_grid = float(np.nanmin(lons))
            lon_max_grid = float(np.nanmax(lons))
            crosses_seam = (lon_left > lon_right) or (
                lon_min_grid >= 0.0 and lon_max_grid > 180.0 and lon_left < 0.0 < lon_right
            )
            if crosses_seam:
                shifted = ((lons - lon_left) % 360.0) + lon_left
                order = np.argsort(shifted)
                ds = ds.isel({lon_name: order}).assign_coords({lon_name: shifted[order]})
                ds = ds.sel({lon_name: slice(lon_left, lon_left + span)})
                if lon_left >= -180.0 and lon_left + span <= 180.0:
                    ds = ds.assign_coords({lon_name: (((ds.coords[lon_name].values + 180.0) % 360.0) - 180.0)})
            else:
                lo, hi = lon_left, lon_right
                if lon_min_grid >= 0.0 and lon_max_grid > 180.0 and (lo < 0.0 or hi < 0.0):
                    lo = lo % 360.0
                    hi = hi % 360.0
                if lons[0] > lons[-1]:
                    ds = ds.sel({lon_name: slice(hi, lo)})
                else:
                    ds = ds.sel({lon_name: slice(lo, hi)})
    return ds


def subset_file(
    input_file: str,
    output_file: str,
    top: float,
    bottom: float,
    left: float,
    right: float,
) -> str:
    """Spatially subset a GRIB/GRIB2 or NetCDF file to [top, bottom, left, right] and return output path."""
    in_path = Path(input_file)
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = in_path.suffix.lower()

    if ext in (".grib", ".grib2", ".grb", ".grb2"):
        crop_coords(str(in_path), str(out_path), left, right, bottom, top)
        return str(out_path.resolve())

    import xarray as xr

    staging = out_path.parent / f".{out_path.name}.{uuid.uuid4().hex[:8]}.part"
    try:
        with xr.open_dataset(str(in_path)) as root_ds:
            if len(root_ds.data_vars) > 0:
                cropped = _crop_xarray_dataset(root_ds, top, bottom, left, right)
                cropped.to_netcdf(str(staging))
                os.replace(str(staging), str(out_path))
                return str(out_path.resolve())

        import netCDF4

        with netCDF4.Dataset(str(in_path), "r") as nc:
            groups = list(nc.groups.keys())
        if not groups:
            raise ValueError(f"No variables or groups found in NetCDF file: {in_path}")

        for idx, gname in enumerate(groups):
            with xr.open_dataset(str(in_path), group=gname) as gds:
                cropped = _crop_xarray_dataset(gds, top, bottom, left, right)
                cropped.to_netcdf(str(staging), group=gname, mode="w" if idx == 0 else "a")
        os.replace(str(staging), str(out_path))
    finally:
        if staging.exists():
            try:
                staging.unlink()
            except OSError:
                pass
    return str(out_path.resolve())
    return str(out_path.resolve())
