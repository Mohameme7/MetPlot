"""Central model registry, catalog loader, parser factory, and download helper."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable

from MetPlot.Downloader.Parsers.ModelAbstract import Selection, WeatherModel
from MetPlot.Variables import catalog_path


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and factory entry for a supported NWP model."""

    id: str
    label: str
    catalog_dir: str
    ensemble: bool = False
    default_file_extension: str = ".grib2"
    _factory: Callable[..., WeatherModel] | None = None


def _build_gfs(*, html: bytes | str | None = None, timeout: float = 30.0) -> WeatherModel:
    import httpx
    from MetPlot.Downloader.Parsers.NomadsUtils import GFSUSE, NomadsParse

    if html is None:
        response = httpx.get(NomadsParse.BASEURL, follow_redirects=True, timeout=timeout)
        response.raise_for_status()
        html = response.content
    return GFSUSE(html)


def _build_gefs(res: str) -> Callable[..., WeatherModel]:
    def _factory(**_kwargs: Any) -> WeatherModel:
        from MetPlot.Downloader.Parsers.NomadsUtils import GEFSUSE

        return GEFSUSE(res)

    return _factory


def _build_gem(product: str) -> Callable[..., WeatherModel]:
    def _factory(**_kwargs: Any) -> WeatherModel:
        from MetPlot.Downloader.Parsers.GEM import GEMUSE

        return GEMUSE(product)

    return _factory


def _build_icon(**_kwargs: Any) -> WeatherModel:
    from MetPlot.Downloader.Parsers.icon import ICONUSE

    variables, _ = load_catalog("icon")
    return ICONUSE(variables)


def _build_ecmwf(product: str) -> Callable[..., WeatherModel]:
    def _factory(**_kwargs: Any) -> WeatherModel:
        from MetPlot.Downloader.Parsers.ecmwf import ECMWFUSE

        return ECMWFUSE(product)

    return _factory


def _build_ukmo(**_kwargs: Any) -> WeatherModel:
    from MetPlot.Downloader.Parsers.ukmo import UKMOUSE

    return UKMOUSE()


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("gfs", "GFS", "GFS", _factory=_build_gfs),
    ModelSpec("gefs_0p50", "GEFS 0.50°", "GEFS/0P50", ensemble=True, _factory=_build_gefs("0P50")),
    ModelSpec("gefs_0p25", "GEFS 0.25°", "GEFS/0P25", ensemble=True, _factory=_build_gefs("0P25")),
    ModelSpec("gem", "GEM", "CMC/GEM", _factory=_build_gem("GEM")),
    ModelSpec("icon", "ICON", "ICON", _factory=_build_icon),
    ModelSpec("geps", "GEPS", "CMC/GEPS", ensemble=True, _factory=_build_gem("GEPS")),
    ModelSpec("ecmwf_ifs_0p1", "ECMWF IFS 0.1°", "ECMWF/IFS", _factory=_build_ecmwf("IFS_0P1")),
    ModelSpec("ecmwf_ifs_0p25", "ECMWF IFS 0.25°", "ECMWF/IFS", _factory=_build_ecmwf("IFS_0P25")),
    ModelSpec("ecmwf_aifs_0p25", "ECMWF AIFS 0.25°", "ECMWF/AIFS", _factory=_build_ecmwf("AIFS_0P25")),
    ModelSpec(
        "ecmwf_ifs_ens_0p1",
        "ECMWF IFS ENS 0.1°",
        "ECMWF/IFS_ENS",
        ensemble=True,
        _factory=_build_ecmwf("IFS_ENS_0P1"),
    ),
    ModelSpec(
        "ecmwf_ifs_ens_0p25",
        "ECMWF IFS ENS 0.25°",
        "ECMWF/IFS_ENS",
        ensemble=True,
        _factory=_build_ecmwf("IFS_ENS_0P25"),
    ),
    ModelSpec(
        "ecmwf_aifs_ens_0p25",
        "ECMWF AIFS ENS 0.25°",
        "ECMWF/AIFS_ENS",
        ensemble=True,
        _factory=_build_ecmwf("AIFS_ENS_0P25"),
    ),
    ModelSpec(
        "ukmo",
        "UKMO Global 10km",
        "UKMO/GLOBAL",
        default_file_extension=".nc",
        _factory=_build_ukmo,
    ),
)

_SPEC_LOOKUP: dict[str, ModelSpec] = {}
for _spec in MODELS:
    _SPEC_LOOKUP[_spec.id.lower()] = _spec
    _SPEC_LOOKUP[_spec.label.lower()] = _spec


def get_model_spec(name: str) -> ModelSpec:
    """Resolve a model's ModelSpec by canonical ID or display label (case-insensitive)."""
    key = str(name or "").strip().lower()
    spec = _SPEC_LOOKUP.get(key)
    if spec is None:
        valid = ", ".join(m.id for m in MODELS)
        raise KeyError(f"Unsupported weather model {name!r}. Available models: {valid}")
    return spec


def list_models(*, details: bool = False) -> list[str] | list[ModelSpec]:
    """Return available model IDs, or full ModelSpec entries when details=True."""
    if details:
        return list(MODELS)
    return [m.id for m in MODELS]


def catalog_files(name: str) -> tuple[str, str]:
    """Return (params_json_path, levels_txt_path) for a registered model."""
    spec = get_model_spec(name)
    return (
        catalog_path(spec.catalog_dir, "MERGED_PARAMS.json"),
        catalog_path(spec.catalog_dir, "VERTICAL_LEVELS.txt"),
    )


@lru_cache(maxsize=32)
def _load_catalog_by_dir(catalog_dir: str) -> tuple[dict[str, Any], tuple[str, ...]]:
    params_file = Path(catalog_path(catalog_dir, "MERGED_PARAMS.json"))
    levels_file = Path(catalog_path(catalog_dir, "VERTICAL_LEVELS.txt"))
    variables = json.loads(params_file.read_text(encoding="utf-8"))
    levels = tuple(
        line.strip()
        for line in levels_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    return variables, levels


def load_catalog(name: str) -> tuple[dict[str, Any], list[str]]:
    """Load and return (variables_dict, levels_list) for a registered model."""
    spec = get_model_spec(name)
    variables, levels = _load_catalog_by_dir(spec.catalog_dir)
    return dict(variables), list(levels)


def get_model(
    name: str,
    *,
    html: bytes | str | None = None,
    timeout: float = 30.0,
) -> WeatherModel:
    """Instantiate a WeatherModel parser by canonical ID or display label."""
    spec = get_model_spec(name)
    if spec._factory is None:
        raise RuntimeError(f"Model {spec.id!r} has no factory configured")
    return spec._factory(html=html, timeout=timeout)


def download_urls_to_file(
    parser: WeatherModel,
    urls: list[Any],
    selection: Selection,
    output_path: str | Path,
    *,
    cancel_event: Any = None,
    stats_callback: Callable[[int], None] | None = None,
    strict: bool = False,
) -> bool:
    """Stream URLs for a Selection directly to disk, assemble, and finalize output_path."""
    from MetPlot.Downloader.MemoryDownload import Downloader

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.parent / f".{out.name}.{uuid.uuid4().hex[:8]}.part"

    try:
        if parser.can_stream_concat():
            with Downloader(
                urls,
                selection.queue,
                cancel_event=cancel_event,
                stats_callback=stats_callback,
            ) as dl:
                succeeded, failed = dl.download_to_file(
                    staging,
                    decompress_bz2=parser.decompress_bz2_chunks,
                )
            if cancel_event is not None and cancel_event.is_set():
                return False
            if strict and failed:
                raise RuntimeError(
                    f"{failed} of {len(urls)} download requests failed; no output was written"
                )
            if succeeded == 0:
                raise RuntimeError("No valid data chunks were downloaded")
        else:
            with tempfile.TemporaryDirectory(prefix=".metplot_dl_", dir=str(out.parent)) as tmp_dir:
                with Downloader(
                    urls,
                    selection.queue,
                    cancel_event=cancel_event,
                    stats_callback=stats_callback,
                ) as dl:
                    chunk_paths = dl.download_to_dir(tmp_dir)
                if cancel_event is not None and cancel_event.is_set():
                    return False
                failed = sum(1 for p in chunk_paths if p is None)
                if strict and failed:
                    raise RuntimeError(
                        f"{failed} of {len(chunk_paths)} download requests failed; no output was written"
                    )
                wrote = parser.assemble_files(chunk_paths, staging, sel=selection)
                if not wrote:
                    raise RuntimeError("No valid data chunks remained after postprocessing")

        os.replace(str(staging), str(out))
        parser.finalize(str(out), selection)
        return True
    finally:
        if staging.exists():
            try:
                staging.unlink()
            except OSError:
                pass


def download(
    model: str | WeatherModel,
    selection: Selection,
    output_path: str | Path,
    *,
    html: bytes | str | None = None,
    cancel_event: Any = None,
    stats_callback: Callable[[int], None] | None = None,
    strict: bool = True,
) -> Path:
    """Download a Selection for a model by streaming to disk, and return the output Path."""
    parser = model if isinstance(model, WeatherModel) else get_model(model, html=html)
    links = parser.build_urls(selection)
    if not links:
        raise ValueError("Selection produced no download URLs")

    out = Path(output_path)
    download_urls_to_file(
        parser,
        links,
        selection,
        out,
        cancel_event=cancel_event,
        stats_callback=stats_callback,
        strict=strict,
    )
    return out
