# MetPlot GUI Guide

This guide is for using the desktop application: downloading forecast data,
processing and plotting it, building formulas, saving reusable presets, and
running Python scripts in Script Studio.

## Contents

- [The GUI at a glance](#the-gui-at-a-glance)
- [Download forecast data](#download-forecast-data)
- [Process data](#process-data)
- [Plot a dataset](#plot-a-dataset)
- [Analyze and compare](#analyze-and-compare)
- [Build and export a figure](#build-and-export-a-figure)
- [Formula builder](#formula-builder)
- [Presets and reusable configuration](#presets-and-reusable-configuration)
- [Python Script Studio](#python-script-studio)
- [GUI source map](#gui-source-map)
- [Troubleshooting](#troubleshooting)

## The GUI at a glance

The application is built with NiceGUI and organized around pages:

| Page | Typical use |
| --- | --- |
| **Home** | Start or continue a workflow |
| **Download** | Select a model, run, fields, levels, region, and download output |
| **Process** | Interpolate forecast times, regrid ICON, or subset a file |
| **Plot** | Load GRIB/NetCDF data, style map layers, animate, analyze, and export |
| **Verify** | Compare forecast soundings with observed balloon profiles, or try a demo |
| **Settings** | Configure application behavior |
| **Colormap Studio** | Create, preview, import, or export palettes |

A typical workflow is **Download → Process (optional) → Plot**. Existing GRIB
or NetCDF files can be loaded directly into **Plot**. To run the desktop GUI
from source, use the [library environment](library.md#set-up-the-source-checkout),
then run these commands from the repository root:

```sh
python -m pip install "nicegui>=3.16,<4" pywebview==5.4 customtkinter opencv-python-headless
python -m GUI.main
```

The desktop window uses your platform's webview. For Linux system package
requirements and a PyInstaller build example, see the
[build workflow](../.github/workflows/build.yml).

The downloader's **Unified IDs** are normalized concepts such as `t2m`,
`tp`, `msl`, and `gh500`. A Unified ID can map to different native parameter
names and levels for different models. Prefer these when you want a reusable
selection across models; use native model parameters when you need a specific
catalog entry.

## Download forecast data

1. Open **Download**, select **NWP Forecast Models**, and choose a model.
2. Pick an available date and run/cycle (UTC initialization time). For
   multiple cycles of that model, select each date/cycle and click **+ Queue Run**.
   Clear the queue to return to a single run.
3. Select variables and their required levels. To populate the selections
   from Unified IDs or a **Bundle**, choose them and click **Apply to Model**,
   then check the selected parameters and levels for that particular model.
4. Choose a region using the coordinate inputs/map. Leave the region unset for
   a global download.
5. Click **Download Forecast...**, then choose forecast lead hours. For an
   ensemble, check the available member options. For multiple runs, separate
   files keep the initialization cycles distinct; use separate files for UKMO
   NetCDF runs.
6. Click **Choose Save Path & Download**. Use **Open in Plotter** when offered,
   or open the resulting file manually. UKMO writes NetCDF; most other model
   downloads write GRIB.

### Example: surface weather selection

For a compact surface overview, select the equivalent of:

- 2 m temperature (`t2m`)
- Mean sea-level pressure (`msl`)
- 10 m U/V wind (`u10`, `v10`)
- Total precipitation (`tp`)

Choose hours such as 0, 6, 12, and 18, and a regional box for your area of
interest. Exact available hours depend on model and run.

### Example: synoptic charts

For a mid-tropospheric chart, choose 500 hPa geopotential height (`gh500`),
and optionally U/V wind at 500 hPa (`u500`, `v500`). Combine that with
precipitation (`tp`) if you want a surface precipitation layer as well.

For soundings, begin with **Skew-T Full Sounding (All Levels)**, then check
temperature, moisture, U/V wind, and height at pressure levels before
downloading. A surface-only bundle will not support a vertical profile.

### Example: ensemble fields

Choose an ensemble product (such as GEFS, GEPS, or an ECMWF ensemble) and
download the parameter/member data needed for your analysis. Ensemble
operations need a member dimension; if the data is stored under a different
dimension name, the formula engine recognizes common aliases such as
`number`, `member`, `ensemble`, and `realization`.

### Example: make a satellite loop

1. On **Download**, switch to **Satellite Imagery (NetCDF)**.
2. For Europe, try **EUMETSAT MTG-I1** with GeoColour RGB. For the Americas,
   try **NOAA GOES-19** with **C13** (clean IR window). Start with one product,
   a regional box, a short UTC time window, and a modest resolution.
3. Choose a cadence compatible with your product. WMS uses an image-size
   limit; GOES has sector and grid-resolution selections. Use CONUS only
   where your requested area is covered.
4. Click **Download Satellite NetCDF...**, save the file, and use **Open in
   Plotter**. EUMETSAT WMS frames are rendered
   imagery; GOES IR is a numeric temperature field and can use a scalar
   colormap. Compare available timestamps before overlaying forecast layers.

## Process data

The **Process** page provides tools that can be useful before plotting:

- **Time Interpolation:** browse for a multi-step GRIB, choose **Target Step**
  (such as 1h or 30 min), then **Interpolate & Save NetCDF**. Try **Grouped
  NetCDF** for a file combining incompatible groups of fields.
- **ICON regridding:** convert unstructured ICON data to a regular latitude /
  longitude grid.
- **Region subset:** crop data to a smaller area.

For unstructured ICON, regrid first (0.25° is the lighter starting option),
then send the result to **Region Subset** or open it in **Plot**. Example:
regrid a global ICON file, subset to north `51`, south `43`, west `3`, east
`17`, and verify that the saved image covers the Alps. Interpolation in time
is linear; accumulation periods and resets need separate handling.

## Plot a dataset

Open a GRIB or NetCDF file on **Plot**, or paste a local path and click **Load**.
The clock at the bottom selects the displayed frame; an individual layer
can also have a level, member, or another extra dimension to choose in **Style**.

| Control | What to use it for |
| --- | --- |
| **Layers → + Scalar** | Add a field as another layer. Select the layer to switch its field and style. |
| **Layers → + Wind** | Pick matching U and V components, then choose a wind rendering style. |
| **Layer stack** | Solo, hide, duplicate, reorder, or remove layers. Reordering changes which layers are drawn over others. |
| **Style** | Set colormap, opacity, bounds, dimensions, display units, and contour styling. **Frame** fits the current frame; **All** fits across time; **±Sym** centers a range around zero; **CPT** uses palette bounds. |
| **Map & Labels** | Configure map backgrounds, projection and visual map/HUD options. |
| **Playback** | Scrub or play the time axis. **A–B** sets a playback interval; use repeat to change looping behavior. |
| **Recent Datasets & Templates** | Reopen earlier files/projects or use the merge action on a recent dataset to add it to the active workspace. |

**Example: make a surface forecast map.** Load a file with 2 m temperature,
mean sea-level pressure, and 10 m winds. Use temperature as the base scalar.
Add pressure as a second scalar and choose its contour style; lower the
overlay opacity if needed. Add U and V from 10 m as a wind layer. Check that
the fields refer to the same valid time. For a temperature animation, fit the
color bounds with **All** once so the displayed colors stay comparable across
frames. Label pressure and temperature units according to the actual values:
a label alone will not turn Pa into hPa or kelvin into °C.

## Analyze and compare

| Tool on Plot | How to try it | Inputs and interpretation |
| --- | --- | --- |
| **Meteogram** | Turn it on, then click a point in the data area. | Time-varying fields give a point series; ensemble data can show a plume. Compare initialization and valid time when comparing runs. |
| **Skew-T** | Set the time, click **Skew-T**, then click a location. | Pressure-level temperature and moisture for the thermodynamic profile; wind components and height support additional diagnostics such as the hodograph. |
| **Cross-Sec** | Select a vertically resolved field and time, then click point A and point B. | A single-level field cannot show variation with height or pressure along the line. |
| **Traj** | Choose forward/backward, matching U and V, and a start frame/level; click **Click Map to Trace**, then pick a start point. | Use time-varying winds. To explore vertical motion, try **Launch 3D Omega Demo** or select compatible vertical motion and wind levels for a real file. |
| **Diff (A − B)** | Load/merge two runs, then set **Variable A (Target Grid)** and **Variable B (Subtracted)**. | B is regridded to A for the subtraction. Match field meaning, units, levels, and valid times before interpreting the output. |
| **Ensemble / Spaghetti** | Select an ensemble variable; add a statistic layer or set an iso-contour and click **Draw Spaghetti**. | A statistic summarizes loaded members; spaghetti draws a contour for individual members. A 5520 gpm height contour is only applicable when the field's numeric values are in gpm. |
| **Panel / Ensemble Grid** | Choose a panel grid to view several fields or members side by side. Enable **Sync Camera** for linked navigation. | Prefer the same range and projection for like-for-like comparisons. **Swipe / Split-Screen Compare** in Layers is an alternative for two layers on one view. |

### N-D Plot Studio: make a Hovmöller diagram

Open **N-D Plot Studio (Any Dims & Overlays)** and choose a variable with time,
latitude, and longitude. Set X to longitude and Y to the time/step dimension
(or use the corresponding quick preset). Under **Remaining Dimensions
(Slice / Reduce)**, average a latitude range or fix one latitude. Choose a
filled plot and click **Render Plot**. Use **+ Add Overlay** to draw a
compatible field's contours on the same axes. For a vertical time section,
use time and pressure as axes and fix the horizontal location. The studio
provides **Export PNG (300 DPI)**, **Export .nc**, and **Export CSV** for its
rendered plot or data.

### Verify against a balloon sounding

Open **Verify**, choose an offline case, and click **Run Demo Scenario** to
learn the scorecards and plots before loading real data. For a real
comparison, choose a WMO station (or enter its ID), set the balloon date and
hour in UTC, use **Add Model File...** for one or more pressure-level
forecasts, then click **Fetch Balloon & Score All**. Use files covering the
station and observation time, and check the reported valid time and forecast
lead. The simulated fallback is useful for exploring the interface; it
doesn't measure a real forecast. Read temperature/dew-point errors, wind and
height diagnostics, and the optional persistence comparison alongside the
composite grade.

## Build and export a figure

1. On **Plot**, set up layers, time, and projection. Open **Figure Studio**
   and choose an aspect ratio and margins for your figure.
2. Add widgets such as **+ Text / Formula**, **+ Colorbar**, **+ Scale Bar**,
   and **+ Image / Logo**. Position them on the figure; choose the intended
   layer for a bound colorbar.
3. For a text widget, try `Forecast: {model} · {valid_time}` or
   `View mean: {mean(active):.2f} {units}`. Use the studio's snippet buttons.
   These expressions label the current view; use **+ Formula** on **Layers**
   when you want to compute a new field.
4. Save the layout for reuse or **Export** it as standalone layout JSON.
   Save a **.metplot Project** to capture the plot workspace; keep the data
   files available at the referenced paths.
5. Use **Snapshot PNG** for a still or **Export MP4 / GIF** (movie icon) for
   an animation. Select the output region, resolution, start/end steps,
   FPS and HUD as appropriate. Test a short export first; MP4 depends on
   the installed video encoder/runtime.

To create a palette, open the **Colormap Studio**, choose **+ New Colormap**
or **Import .CPT**, adjust the stops and the smooth/discrete mode, and choose
**Save to MetPlot** to reuse it. Use **Export .CPT...** to share the palette.

## Formula builder

1. Load a file, then open **Plot → Layers → + Formula**.
2. Pick **Load Formula Preset** or fill out **Derived Parameter Name** and
   **Formula Expression**. Click variable chips to insert their names.
3. Set **Display Units** to the units the calculation produces. Use **Save
   as Preset** to reuse the expression; add a description in **Settings → Formulas**.
4. Click **Evaluate & Add Layer**, then use **Style** to set its palette and
   bounds. The result must retain both horizontal dimensions. It can also
   retain time, pressure, and member dimensions.

Formulas are **not arbitrary Python**. The expression is parsed and validated
against an allowlist; imports, attribute access, and general Python statements
are not supported. Use Python Script Studio for custom code.

### Referencing variables

Use a variable's formula name shown in the interface. Names containing
characters that are not valid in a Python identifier (for example `2t` or
`precipitation_accumulation-PT01H`) are normalized by the formula engine, so
you can use the displayed identifier in an expression. If uncertain, choose
the field from the UI or use a model's Unified ID.

For repeated names, use the numbered aliases displayed on the variable chips.
Unified IDs can select a configured level or apply a user-configured scale
and offset; a directly loaded name takes precedence. Formulas align matching
xarray coordinates without regridding. Use **Diff (A − B)** for two different
grids. The selected layer's frame and level don't automatically limit the
formula inputs; slice explicitly when needed.

### Try the examples without downloading data

Save the following as `make_practice_file.py` and run it in the library
environment with `python make_practice_file.py`. Open `metplot_practice.nc`
in **Plot**. It contains synthetic fields with four forecast steps and three
precipitation ensemble members.

```python
import numpy as np
import xarray as xr

time = np.datetime64("2026-06-01T00:00") + np.arange(4) * np.timedelta64(6, "h")
lat = [51.0, 50.0, 49.0]
lon = [4.0, 5.0, 6.0, 7.0]
shape = (len(time), len(lat), len(lon))
grid = ("time", "latitude", "longitude")
temperature = 270 + np.arange(4)[:, None, None] + np.arange(4)[None, None, :]
precipitation = np.arange(4)[None, :, None, None] * np.array([2, 4, 6])[:, None, None, None]
ds = xr.Dataset(
    {
        "t2m": (grid, np.broadcast_to(temperature, shape), {"units": "K"}),
        "u10": (grid, np.full(shape, 3.0), {"units": "m s-1"}),
        "v10": (grid, np.full(shape, 4.0), {"units": "m s-1"}),
        "tp": (("number", *grid), np.broadcast_to(precipitation / 1000, (3, *shape)), {"units": "m"}),
    },
    coords={"time": time, "latitude": lat, "longitude": lon, "number": [0, 1, 2]},
)
ds.to_netcdf("metplot_practice.nc")
```

### Arithmetic and field math

```text
sqrt(u10**2 + v10**2)
```

Wind speed magnitude from matching U and V component fields. The two inputs
must be compatible in grid, dimensions, and level. On the practice file it is
5 m/s throughout. For temperatures in kelvin, try `t2m - 273.15` and set units to `°C`.

```text
t2m - mean(t2m, dim='time')
```

An anomaly relative to the mean over the time dimension. If you intend a
different reference period, slice the time range first using `time_slice`.

```text
where(t2m < 273.15, 1, 0)
```

A simple below-freezing mask (assuming the input is in kelvin).
Use `where((t2m >= 273.15) & (t2m < 278.15), t2m - 273.15, nan)` to
show only temperatures from 0 to below 5 °C. Parenthesize comparisons
and use `&` and `|` for array conditions.

### Reduction and ensemble examples

```text
mean(tp, dim='number') * 1000
```

Ensemble mean precipitation in millimeters if the source is in meters.

```text
std(tp, dim='number') * 1000
```

Ensemble standard deviation with the same unit conversion.

```text
prob(tp * 1000 > 10, dim='number')
```

Percentage of ensemble members exceeding 10 mm. `prob` returns a percentage
from 0 to 100. On the practice file's last frame, two of three members
exceed the threshold, giving about 66.7%. A `NaN` compared with `>` is
false and still counts in the denominator. Try
`percentile(tp * 1000, 90, dim='number')` for the 90th percentile in mm.

Use `dim='time'`, `dim='number'`, and `dim='level'` as common shortcuts.
Use the exact name to disambiguate. A coordinate named `valid_time` may
be attached to a dimension named `step`, rather than being an axis itself.

### Time operations

The formula engine includes time-aware helpers:

```text
diff(tp, dim='time') * 1000
```

Difference from one time step to the next, suitable for deriving increments
from a cumulative quantity within one uninterrupted accumulation. `diff`
retains the input time axis, filling unmatched values (including the first
frame) with zero. Negative jumps can indicate resets.

```text
cumsum(diff(tp, dim='time'), dim='time') * 1000
```

Running sum of increments in mm relative to the first frame. Summing a rate
directly does not yield a depth; the time interval is needed.

```text
daily_mean(t2m)
```

Daily mean along the time dimension.

```text
rolling_mean(t2m, window='24h', dim='time')
```

Trailing mean. A duration is converted to a step count from the median
time spacing; this does not duration-weight irregular samples. Pass a step
count such as `3` directly if that is the desired window.

```text
time_slice(t2m, start='-48h')
```

Keep the final 48 hours. Time bounds can also use strings such as `'2d'`,
`'12h'`, or calendar dates such as `'2026-06-01'`. Positive durations are
relative to the first timestamp, negative durations to the last. String
bounds include matching endpoints; `time_slice(t2m, start=0, end=2)`
selects the first two frames with integer indices.

```text
period_sum(diff(tp, dim='time') * 1000, period='24h')
```

Sum increments into 24-hour bins. Increments belong to their end timestamps,
so check bin boundaries when crossing midnight. If the source already
contains non-overlapping interval amounts, sum those without `diff`.
Other helpers include `period_mean`,
`period_max`, `period_min`, and `period_std`; they accept optional `start`,
`end`, and `dim` arguments. `period_max(t2m - 273.15, period='all',
start='0h', end='12h')` produces a single maximum-over-window map.

### Selection and basic function reference

Use `sel` for coordinate selection (nearest coordinate is used), and `isel`
for positional indexing. Enter each line as a separate formula. The first
requires a pressure-level temperature field named `t` with pressure in hPa;
the second works with the practice file:

```text
sel(t, isobaricInhPa=850)
isel(t2m, time=0)
```

Common functions include:

- Arithmetic: `+`, `-`, `*`, `/`, `//`, `%`, `**`
- Comparisons and conditions: `<`, `<=`, `>`, `>=`, `==`, `!=`, `where`
- Reductions: `sum`, `mean`, `std`, `min`, `max`, `percentile`, `prob`
- Time: `diff`, `cumsum`, `daily_mean`, `time_slice`, `rolling_mean`,
  `period_mean`, `period_sum`, `period_max`, `period_min`, `period_std`
- Math: `abs`, `sqrt`, `log`, `log10`, `exp`, `sin`, `cos`, `tan`,
  `arctan2`, `hypot`, `clip`, `minimum`, `maximum`
- Constants: `nan`, `pi`

`sum`, `mean`, `std`, `min`, and `max` accept `dim=...`. Always check units,
coordinate alignment, and physical meaning: the formula engine evaluates
array math; it does not infer meteorological unit conversions.

## Presets and reusable configuration

### Create a custom application theme

Open **Settings → Themes → + New Theme**. Give the theme a name and choose
a starting palette. Pick light or dark mode, then adjust the background,
panels, inputs, borders, text, secondary text, and accent. Use the color
pickers or type a six-digit hex value such as `#38BDF8`. The sample updates
as you edit. **Save & Apply** adds the theme to **Custom themes**, where
you can select, edit, or delete it later. Custom themes are included in
settings backups; map data palettes are configured separately in **Plot → Style**.

MetPlot saves user settings and presets under:

```text
~/.metplot_cache/user_presets.json
```

### Plot playback

Under **Settings → Plot Playback**, **Balanced** targets 3 GB of RAM and
uses a 5 GB disk cache by default. **Eco** reduces the playback budget;
**Performance** allows more memory and higher refresh rates. Enable
**Show playback statistics** to see buffer depth, frame rate and memory
estimates. Reopen the plot after applying display settings.

MetPlot caches decoded frames as the plot requests variables, levels and
times. **Clear playback cache** removes cached copies without touching
your datasets. You can also change the disk limit or turn disk caching
off. Playback can use a coarser grid when zoomed out; still and video
exports use native grid resolution.

On Windows, `~` refers to the user's home directory. The application may also
create cache/session files alongside it. Avoid editing the JSON while MetPlot
is running, and keep a backup before making manual changes.

The preset store includes formulas, download bundles, plot presets, custom
map layers, custom colormaps, and settings. Use the corresponding UI controls
to create, update, or delete these items where available.

### Example: save a formula

Create a formula named `10 m Wind Speed` with this expression:

```text
sqrt(u10**2 + v10**2)
```

Set the units to `m/s` and add a short description. Save it; it will then be
available as a reusable formula. Confirm the two source fields use the same
level and compatible units.

### Example: build a download bundle and plot preset

In **Download → Manage IDs & Bundles** or **Settings → Download Bundles**,
create `Surface Quicklook` with `t2m`, `msl`, `u10`, `v10`, and `tp`. Apply
it on the Download page and verify which selections the model supports.

To reuse a layer configuration, build your layers and click **Save Current
Layers as Preset** in Plot. Use the **Plot Preset** dropdown and **Apply
Plot Preset** on the next file. The fields must be present or resolvable.
A project stores a more complete workspace, and a figure layout stores
the figure composition. Neither bundles the weather files.

### Example: give a shared field one name across models

In **Manage IDs & Bundles → Unified IDs**, create an ID such as `surface_c`.
Choose a model's download field and level (for GFS, `TMP` and
`lev_2_m_above_ground`). Configure the plot match to the variable name
actually decoded in your file, such as `t2m`, and use the model's **Extra
Options** to set offset `-273.15` only if its raw field is in kelvin.
Save the mapping and evaluate `surface_c` as a formula in a file that
matches it. Set **Display Units** to `°C` and compare against
`t2m - 273.15` before reusing it. When adding another model, repeat the
download mapping and check that model's units independently. Avoid giving
the alias the same name as a loaded field, which would bypass the mapping.

### Backup and portability

Use **Settings → Export Backup** and **Import Backup** to move presets,
and choose merge or replace deliberately. User scripts are stored
separately; keep exported scripts, standalone figure layout JSON, projects,
and weather files separately where needed.

## Python Script Studio

Script Studio is for computations that exceed the formula language. It runs
Python scripts in a separate worker process/interpreter and exposes loaded
variables through a small context object. Scripts can use the scientific
packages available in the selected interpreter, including NumPy, xarray, and
SciPy when installed.

Open **Plot → Layers → + Script** after loading a dataset. Choose a starter,
paste code, or use **Import .py**. Click **Parse Params** after editing
parameter definitions, then select fields and set values. Choose **Run &
Add Layer**. The first output becomes a layer; select additional outputs
as variables for other layers. The successful run closes the dialog, and
**Export .nc** applies to the last output of that dialog instance. For a
durable result regardless of whether you can access that button, use an
explicit output path as shown below. **Save Script** keeps the code in
your library; **Export .py** saves a shareable source file.

The plot's layer settings do not automatically slice script inputs.
For errors, open **Console Output & Tracebacks**. Use **Stop** to cancel
a running job. Reopening a project does not rerun scripts automatically.

### Script structure

Scripts define `compute(ctx)` and return an `xarray.DataArray`, an
`xarray.Dataset`, or a `dict[str, DataArray]`:

```python
META = {
    "name": "Scaled temperature",
    "description": "Multiply a selected field by a configurable factor.",
}

PARAMS = {
    "var": {"type": "var", "default": "t2m", "label": "Input variable"},
    "scale": {
        "type": "float",
        "default": 1.0,
        "min": 0.1,
        "max": 5.0,
        "step": 0.1,
        "label": "Scale factor",
    },
}

def compute(ctx):
    field = ctx.get(ctx.params["var"])
    result = (field * float(ctx.params["scale"])).assign_attrs(field.attrs)
    return result.rename("scaled_temperature")
```

`META` and `PARAMS` are optional. If present, write them as top-level
literal dictionary assignments so the UI can read them without executing
the code.

| `type` | Control | Example specification |
| --- | --- | --- |
| `var` | Loaded-variable or Unified ID dropdown | `{"type": "var", "default": "t2m", "label": "Temperature"}` |
| `int` | Integer input | `{"type": "int", "default": 0, "min": 0, "step": 1}` |
| `float` | Numeric input | `{"type": "float", "default": 0.5, "min": 0, "max": 1, "step": 0.1}` |
| `bool` | Switch | `{"type": "bool", "default": True}` |
| `str` | Text field (fallback) | `{"type": "str", "default": "My field"}` |

Return named arrays with horizontal dimensions (`latitude`/`longitude`,
`lat`/`lon`, or `y`/`x`) and usable grid coordinates. Preserve those
coordinates when building an array from NumPy, and use `long_name` and
`units` for output metadata. Multiple arrays written into the same
NetCDF can be aligned by xarray, so prefer compatible coordinates.

### Context methods and attributes

Inside `compute(ctx)`:

- `ctx.get("name")` gets a loaded variable by name or Unified ID.
- `ctx.vars` exposes a mapping of variables to xarray `DataArray` objects.
- `ctx.ds` is the primary xarray `Dataset`.
- `ctx.datasets` lists the opened dataset groups.
- `ctx.meta` includes the plot's `time_idx` for the current run.
- `ctx.params` contains the values entered in the generated parameter
  controls.
- `ctx.progress(fraction, "message")` updates the progress display (`0.0` to `1.0`).
- `ctx.log("message")` writes a message to the console output.

Variable keys are shown in the Script Studio's loaded-variable list; click a
key to insert a `ctx.get(...)` snippet into the editor.

### Example: wind speed and direction

```python
import numpy as np

META = {
    "name": "Wind speed and direction",
    "description": "Return two derived fields from U and V wind components.",
}

PARAMS = {
    "u_var": {"type": "var", "default": "u10", "label": "U component"},
    "v_var": {"type": "var", "default": "v10", "label": "V component"},
}

def compute(ctx):
    u = ctx.get(ctx.params["u_var"])
    v = ctx.get(ctx.params["v_var"])
    speed = np.hypot(u, v).rename("wind_speed")
    # Meteorological direction: direction wind comes from, in degrees.
    direction = (np.degrees(np.arctan2(-u, -v)) + 360) % 360
    direction = direction.where(speed > 0).rename("wind_from_direction")
    speed.attrs.update({"long_name": "Wind speed", "units": "m s-1"})
    direction.attrs.update({"long_name": "Wind from direction", "units": "degrees"})
    ctx.progress(1.0, "Wind fields computed")
    return {"wind_speed": speed, "wind_from_direction": direction}
```

### Example: Gaussian-smoothed field and anomaly

```python
import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter

META = {
    "name": "Smooth field and anomaly",
    "description": "Separate a broad background from smaller-scale variation.",
}

PARAMS = {
    "var": {"type": "var", "default": "t2m", "label": "Input field"},
    "sigma": {"type": "float", "default": 4.0, "min": 0.5, "max": 30.0},
}

def compute(ctx):
    da = ctx.get(ctx.params["var"])
    sigma = float(ctx.params["sigma"])
    values = np.asarray(da.values, dtype=np.float32)
    lat_dim = next(dim for dim in ("latitude", "lat", "y") if dim in da.dims)
    lon_dim = next(dim for dim in ("longitude", "lon", "x") if dim in da.dims)
    sigmas = [sigma if dim in (lat_dim, lon_dim) else 0.0 for dim in da.dims]
    missing = ~np.isfinite(values)
    filled = np.where(missing, 0.0, values)
    weights = gaussian_filter((~missing).astype(np.float32), sigma=sigmas)
    smooth_values = gaussian_filter(filled, sigma=sigmas) / np.maximum(weights, 1e-8)
    smooth_values[missing] = np.nan

    smooth = xr.DataArray(
        smooth_values, dims=da.dims, coords=da.coords,
        name="smooth", attrs=dict(da.attrs),
    )
    anomaly = (da - smooth).rename("anomaly")
    return {"smooth": smooth, "anomaly": anomaly}
```

Large arrays can consume significant memory. The example above loads the field
into NumPy; use dimensions and time slicing carefully for high-resolution or
long time-series data.

### Example: filter the current frame and optionally save it

Use a field in kelvin, such as the practice file's `t2m`. Leave the output
path blank for a preview; enter an absolute path to save a reusable dataset.

```python
from pathlib import Path

PARAMS = {
    "var": {"type": "var", "default": "t2m", "label": "Temperature in K"},
    "threshold": {"type": "float", "default": 0.0, "label": "Threshold (°C)"},
    "keep_colder": {"type": "bool", "default": True, "label": "Keep colder values"},
    "save_path": {"type": "str", "default": "", "label": "Absolute .nc path (optional)"},
}

def compute(ctx):
    field = ctx.get(ctx.params["var"])
    time_dim = next(
        (dim for dim in ("valid_time", "time", "step", "forecast_time") if dim in field.dims),
        None,
    )
    if time_dim is not None:
        index = min(int(ctx.meta.get("time_idx", 0)), field.sizes[time_dim] - 1)
        field = field.isel({time_dim: index})

    celsius = field - 273.15
    threshold = float(ctx.params["threshold"])
    keep = celsius < threshold if ctx.params["keep_colder"] else celsius >= threshold
    out = celsius.where(keep).rename("filtered_temperature")
    out.attrs.update(long_name="Filtered temperature", units="°C")

    save_path = ctx.params["save_path"].strip()
    if save_path:
        target = Path(save_path).expanduser()
        if not target.is_absolute() or target.suffix.lower() != ".nc":
            raise ValueError("Enter an absolute path ending in .nc")
        if target.exists():
            raise FileExistsError(target)
        out.to_netcdf(target)
        ctx.log(f"Saved {target}")
    return out
```

The frame index is positional. It matches the visible frame when the input
shares the plot timeline; for mixed time axes, select by a timestamp instead.
To process every frame, omit the `isel` step.

### Script safety and interpreter

Scripts are Python code and can perform file, network, and other operations
available to the selected interpreter. The separate worker helps isolate
execution from the UI, but it is **not a security sandbox**. Only run scripts
you trust. Select the intended Python interpreter in Script Studio; it must
have the packages imported by your script installed.

Saved scripts live in:

```text
~/.metplot_cache/scripts/
```

Built-in templates include spherical relative vorticity, Gaussian smoothing
and anomaly, and a blank starter. You can modify a built-in template and save
it as a user script. For external Python, install NumPy, xarray, a NetCDF
backend, and any packages you import (e.g. SciPy for smoothing) into that
environment. Use the folder icon by **Python Interpreter** to browse to its
executable.

## GUI source map

| Source | Responsibility |
| --- | --- |
| [`GUI/main.py`](../GUI/main.py), [`GUI/state.py`](../GUI/state.py) | Desktop startup, worker dispatch, app services, native dialogs, and handoffs between pages. |
| [`GUI/components/`](../GUI/components/), [`GUI/pages/`](../GUI/pages/) | Navigation and UI controls. Download assembles model selections; Process calls the file utilities; Plot manages layers and the workspace. |
| [`GUI/modeldownloads.py`](../GUI/modeldownloads.py), [`GUI/pages/satellite_panel.py`](../GUI/pages/satellite_panel.py) | Forecast-hour selection, run batching, download progress, and satellite product selection. |
| [`GUI/plotting_backend.py`](../GUI/plotting_backend.py), [`GUI/templates/PlotMAP.html`](../GUI/templates/PlotMAP.html) | Python reads datasets and supplies grid frames; WebGL draws layers and playback. |
| [`GUI/pages/plot_dialogs.py`](../GUI/pages/plot_dialogs.py), [`GUI/presets_and_formulas.py`](../GUI/presets_and_formulas.py) | Plot dialogs, formula evaluation, and preset storage. |
| [`GUI/pages/script_dialog.py`](../GUI/pages/script_dialog.py), [`GUI/script_engine.py`](../GUI/script_engine.py), [`GUI/script_worker.py`](../GUI/script_worker.py) | Script editor and inputs → worker process and interpreter selection → computation and NetCDF output. |
| [`GUI/meteo_analysis.py`](../GUI/meteo_analysis.py), [`GUI/pages/analysis_dialogs.py`](../GUI/pages/analysis_dialogs.py), [`GUI/pages/verify.py`](../GUI/pages/verify.py) | Meteorological calculations, point analyses, and sounding verification. |
| [`GUI/nd_plotter.py`](../GUI/nd_plotter.py), [`GUI/pages/nd_plot_dialog.py`](../GUI/pages/nd_plot_dialog.py) | Axis selection, slicing and reduction, layered charts, and N-D exports. |
| [`GUI/figure_builder.py`](../GUI/figure_builder.py), [`GUI/pages/studio_panel.py`](../GUI/pages/studio_panel.py), [`GUI/templates/figure_builder.js`](../GUI/templates/figure_builder.js) | Figure layouts, widget controls, and drawing. |

## Troubleshooting

- **No variables in Script Studio:** load a GRIB or NetCDF dataset in the
  Plot page first.
- **A formula says a variable or dimension is missing:** check the loaded
  variable key and its actual dimensions. Model catalogs use different native
  names.
- **Formula result is not a gridded field:** formulas must produce a
  `DataArray`, not a scalar; avoid reducing every dimension.
- **Script import errors:** check the selected interpreter and install
  required packages into that environment.
- **Script ran but output looks wrong:** verify units, coordinate alignment,
  level and time selections, and missing-value behavior.
- **Slow processing or memory errors:** reduce region/time coverage, avoid
  loading every grid point into NumPy, or save a smaller intermediate file.
- **Run or variable unavailable:** model data is published externally and
  differs by cycle, date, and product. Confirm current availability.

For direct Python package APIs, see the [MetPlot library guide](library.md).
