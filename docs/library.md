# MetPlot Python library

Use `MetPlot/` from Python to discover forecast runs, download selected model fields or satellite imagery, process GRIB and NetCDF, and verify model soundings. For interactive plotting, custom formulas, and the in-app script API, see the [desktop guide](gui-guide.md).

- [Set up the source checkout](#set-up-the-source-checkout)
- [Download a GFS forecast](#download-a-gfs-forecast)
- [Choose a model and build a selection](#choose-a-model-and-build-a-selection)
- [Crop, regrid, and interpolate files](#crop-regrid-and-interpolate-files)
- [Download satellite imagery](#download-satellite-imagery)
- [Verify a forecast sounding](#verify-a-forecast-sounding)
- [Add a model](#add-a-model)

## Set up the source checkout

These examples target the code in this repository. From its root, an environment based on the project's [build workflow](../.github/workflows/build.yml) can be created with Conda:

```sh
conda create -n metplot -c conda-forge python=3.12 xarray cfgrib eccodes python-eccodes netcdf4 pandas cartopy numpy scipy matplotlib pillow beautifulsoup4 httpx requests
conda activate metplot
python -m pip install -e . --no-deps
python -m cfgrib selfcheck
```

The editable install keeps imports and bundled data pointed at the checkout. The explicit dependencies supply GRIB decoding and NetCDF writing. If you suspect a stale install, run `python -c "import MetPlot; print(MetPlot.__file__)"` and check the path.

## Download a GFS forecast

This example discovers available GFS runs and downloads one positive forecast
step of 2 m temperature for a regional box using the top-level factory and
`download()` helper:

```python
import MetPlot

model = MetPlot.get_model("gfs")
runs = {day: cycles for day, cycles in model.run_options().items() if cycles}
if not runs:
    raise RuntimeError("NOMADS did not advertise any GFS runs")

day = max(runs)
cycle = runs[day][0]
hours = sorted(h for h in model.forecast_hours(day, cycle) if h > 0)
if not hours:
    raise RuntimeError(f"No positive forecast steps found for {day} {cycle}Z")

selection = MetPlot.Selection(
    hours=[hours[0]],
    variables=["TMP"],
    levels=["lev_2_m_above_ground"],
    run=cycle,
    run_date=day,
    subregion=[51, 45, 4, 12],  # north, south, west, east
)
output = MetPlot.download(model, selection, "gfs_temperature.grib2")
print(f"Wrote {output} for {day} {cycle}Z +{hours[0]}h")
```

`MetPlot.download()` runs `build_urls` → `Downloader` → empty-chunk failure check → `postprocess` → `GribCreation` → `finalize` automatically (pass `strict=False` if you want to keep partial downloads, or use the low-level classes below for custom pipelines). To inspect what decoded:

```python
import cfgrib

groups = cfgrib.open_datasets("gfs_temperature.grib2", backend_kwargs={"indexpath": ""})
try:
    for ds in groups:
        print(dict(ds.sizes), list(ds.data_vars))
        if "valid_time" in ds.coords:
            print(ds.valid_time.values)
finally:
    for ds in groups:
        ds.close()
```

The file can contain several xarray datasets if fields use incompatible levels or coordinates. Use decoded variable names in xarray (or the GUI); `TMP` is a NOMADS request code.

## Choose a model and build a selection

Use `run_options()` to get the provider's date keys and cycles, then `forecast_hours(run_date, run)` for that cycle. Reuse those tokens instead of converting dates to a common format. An initialization of 00Z and a six-hour forecast are different inputs: `run` chooses the initialization cycle, while `hours` chooses lead time. Some providers return fallback hour lists, so a listed step may still be unpublished.

| Model ID (`get_model`) | GUI label | Catalog under `MetPlot/Variables/` | What to know |
| --- | --- | --- | --- |
| `"gfs"` | `GFS` | `GFS` | Integer lead hours; NOMADS handles variable, level, and region filters. `get_model("gfs")` fetches NOMADS HTML automatically (or pass `html=...`). |
| `"gefs_0p50"`, `"gefs_0p25"` | `GEFS 0.50°`, `GEFS 0.25°` | `GEFS/0P50`, `GEFS/0P25` | Product-specific fields and hours; member IDs such as `gec00` and `gep01`. |
| `"gem"`, `"geps"` | `GEM`, `GEPS` | `CMC/GEM`, `CMC/GEPS` | Use the matching catalog: identifiers differ. Region cropping runs after download. |
| `"icon"` | `ICON` | `ICON` | `get_model("icon")` loads the ICON catalog automatically. Levels for pressure-level fields; single-level fields ignore the level list. Regrid unstructured output before cropping it. |
| `"ecmwf_ifs_0p1"`, `"ecmwf_ifs_0p25"`, `"ecmwf_aifs_0p25"` | `ECMWF IFS 0.1°`, `0.25°`, `AIFS 0.25°` | `ECMWF/IFS`, `ECMWF/AIFS` | Reads `.index` files and returns `(url, headers)` byte-range requests. Post-download crop for a region. |
| `"ecmwf_ifs_ens_0p1"`, `"ecmwf_ifs_ens_0p25"`, `"ecmwf_aifs_ens_0p25"` | `ECMWF IFS ENS 0.1°`, `0.25°`, `AIFS ENS 0.25°` | `ECMWF/IFS_ENS`, `ECMWF/AIFS_ENS` | Member selections are product-specific; query `member_options()`. |
| `"ukmo"` | `UKMO Global 10km` | `UKMO/GLOBAL` | NetCDF output. `postprocess` combines the downloaded datasets and applies applicable level/region selections. Use the `.nc` extension. |

`get_model()` and `load_catalog()` accept either the short model ID or the GUI label (case-insensitive):

```python
import MetPlot

print(MetPlot.list_models())
variables, levels = MetPlot.load_catalog("icon")
print(variables["t_2m"])
print(levels[:5])
model = MetPlot.get_model("icon")
```

### Example: inspect ECMWF byte ranges

```python
import MetPlot

model = MetPlot.get_model("ecmwf_ifs_0p25")
runs = model.run_options()
day = max(day for day in runs if runs[day])
cycle = max(runs[day])
hour = min(model.forecast_hours(day, cycle), key=int)
selection = MetPlot.Selection(
    hours=[hour], variables=["t"], levels=["850"], run=cycle, run_date=day,
)
links = model.build_urls(selection)
print(links[:1])  # [(GRIB URL, {"Range": "bytes=..."})] when there is a match
print(model.estimate_size(links, selection), "estimated bytes")
```

Pressure-level ECMWF records require a matching level; use `variables=["2t"], levels=[]` for the near-surface example. For a narrow ensemble test, pick a product's **member option** (e.g. a control member where provided), request one hour and one field, and verify that the decoded data has the expected member coordinates. `None` in an ensemble option indicates the default/all-members request; an empty list is not a request for zero members.

### Download and assembly behavior

- `Downloader(links, queue=None, cancel_event=None, stats_callback=None).submit_downloads()` returns bytes in input order using a thread pool. `stats_callback` receives the byte count of each successful response. A failed request can return `b""`; inspect the chunks before writing.
- Pass strings or `(url, headers)` pairs unchanged. Removing ECMWF's range headers can fetch a full GRIB file for each selected message.
- `GribCreation(chunks, filename)` writes immediately and overwrites an existing file. It concatenates bytes and skips empty chunks. Never use it to join independent NetCDF files; UKMO's `postprocess` supplies a single merged byte stream. Use a separate output name for each UKMO run.
- Run `finalize(filename, selection)` after writing. `estimate_size` is optional and can be approximate; a product that crops after download can transfer much more than the cropped file size. `expected_count` counts requests, not necessarily fields inside the result.

## Crop, regrid, and interpolate files

### Crop an existing file

```python
from MetPlot.Downloader.FileHandler import subset_file

saved = subset_file(
    "forecast.nc", "alps.nc", top=51, bottom=43, left=3, right=17,
)
print(saved)  # absolute output path
```

For GRIB, pass an input with a GRIB suffix (such as `.grib2`) and use a GRIB output name. The helper calls bundled `wgrib2` for the extraction; the executable must work on your platform. For NetCDF, the helper crops one-dimensional `lat`/`latitude` and `lon`/`longitude` coordinates; it is not a general curvilinear or projected-grid crop. If only groups contain variables, it processes the top-level groups separately. Inspect the output extents, especially when working near the dateline or with longitudes stored as 0–360°.

### Regrid ICON to regular latitude/longitude

```python
from MetPlot.Interpolation import regrid_to_netcdf

regrid_to_netcdf("icon.grib2", "icon_regular.nc", resolution=0.25, grouped=True)
```

`resolution` selects 0.125° or 0.25°. The interpolation in space is nearest-neighbor, not conservative remapping. ICON Global's R03B07 coordinates can be retrieved from DWD and cached in `~/.metplot_cache/icon_grids/` if they aren't embedded; other unstructured grids need embedded coordinates. Start with the coarser grid if memory is tight. Set `interp_freq="1h"` only when you also want linear interpolation in *time*.

### Interpolate forecast times

```python
from MetPlot.Interpolation import GribInterpolator

with GribInterpolator("forecast.grib2", freq="1h") as interpolator:
    hourly_groups = interpolator.run()
    for ds in hourly_groups:
        print(dict(ds.sizes))
```

To save instead of inspecting, call `interpolator.to_netcdf("forecast_hourly.nc", grouped=True)` inside the `with` block. Use a file with at least two forecast steps; a single step cannot produce intermediate estimates. Use `grouped=True` for mixed level types that do not combine cleanly into a flat dataset. Time interpolation produces estimated intermediate values within the input range; it does not add independent forecast information or account for accumulation resets. Open a specific output group with `xr.open_dataset(path, group=group_name)`; use `netCDF4.Dataset(path).groups` to inspect names.

## Download satellite imagery

[`satellite.py`](../MetPlot/Downloader/satellite.py) exposes `SATELLITE_SOURCES`, `GOES_BANDS`, and `GOES_SECTORS`. Satellite helpers take a bounding box in **south, north, west, east** order, different from `Selection.subregion`. Pass `None` for the source's default region. Use UTC timestamps and start with one product and a short time window:

```python
from datetime import datetime, timedelta, timezone

from MetPlot.Downloader.satellite import (
    SATELLITE_SOURCES,
    download_eumetview_to_netcdf,
    generate_utc_timestamps,
)

source = next(name for name in SATELLITE_SOURCES if name.startswith("EUMETSAT MTG-I1"))
end = datetime.now(timezone.utc) - timedelta(minutes=30)
times = generate_utc_timestamps(end - timedelta(hours=1), end, step_minutes=20)
download_eumetview_to_netcdf(
    source, ["mtg_fd:rgb_geocolour"], (38, 55, -10, 20), times, "geocolour.nc",
    max_width=640,
)
```

The EUMETView result holds rendered RGBA imagery. For numeric GOES ABI data, use `download_goes_to_netcdf(source, ["C13"], bbox, times, "goes_ir.nc", resolution_deg=0.1, sector="ABI-L2-CMIPF")` with a GOES source and a box within that satellite's coverage. The GOES helper maps nearby scan times to the requests and reprojects to latitude/longitude; IR bands use Celsius, while visible bands are reflectance. Inspect actual available frames before combining them with model output. Both download functions accept `progress_cb(fraction, message)` and a `threading.Event` as `cancel_event`.

## Verify a forecast sounding

This example runs offline with built-in profiles:

```python
from MetPlot.verification import compute_sounding_skill, make_demo_scenario

observed, forecast, persistence = make_demo_scenario("plains_24h")
result = compute_sounding_skill(observed, forecast, persistence=persistence)
print(result["composite_score"], result["grade"])
print(result["temperature"])
print(result["persistence_skill_score"])
```

Try `europe_48h`, `desert_12h`, or `analysis_0h` for other offline scenarios.
To fetch a real observation, choose a station and a UTC launch time for
which a report exists:

```python
from datetime import datetime, timezone

from MetPlot.verification import fetch_wyoming_sounding, find_nearest_station

station = find_nearest_station(35.2, -97.4)
observed = fetch_wyoming_sounding(
    station["stnm"], datetime(2026, 5, 18, 12, tzinfo=timezone.utc),
    region=station["region"],
)
print(observed.source, observed.valid_time)
```

`MetPlot.verification` also exports parsers for archived sounding text, CSV,
and IEM JSON. `SoundingProfile` represents temperature and dew point in °C,
pressure in hPa, height in m, and U/V in m/s. Match the observed and forecast
station and valid time before scoring. `align_profiles_logp` interpolates
over their shared pressure range; `compute_sounding_skill` reports
pressure-weighted errors and a MetPlot composite score. The optional
persistence skill score can be absent when the baseline is unavailable
or unusable.

## Add a model

1. Implement `run_options`, `forecast_hours`, and `build_urls` on the [`WeatherModel`](../MetPlot/Downloader/Parsers/ModelAbstract.py) interface. Put provider URL and metadata rules in the parser; keep request tokens consistent with the catalogs.
2. Implement `member_options` if applicable. Keep decode/merge work in `postprocess` and file-based crop work in `finalize`. Set `default_file_extension` to reflect what you actually write.
3. Add a `MERGED_PARAMS.json` and `VERTICAL_LEVELS.txt` catalog under [`MetPlot/Variables/`](../MetPlot/Variables/). Compare with an existing model that uses the same sort of selectors.
4. Register a `ModelSpec` entry in [`MetPlot/models.py`](../MetPlot/models.py) — this automatically exposes the model to both the Python library (`list_models`, `get_model`, `load_catalog`) and the desktop app's Download page. Add Unified ID mappings in [`GUI/presets_and_formulas.py`](../GUI/presets_and_formulas.py) where the provider has equivalent fields. Check that the catalogs are included in any distribution you build.
5. Test run discovery with recorded provider responses, URL generation, and at least one small real download. Check the decoded grid, times, levels, units, and member coordinates rather than just checking that the output file exists.
