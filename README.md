# MetPlot

A Python library and desktop app for downloading, processing, and plotting weather model data and satellite imagery.

- `MetPlot/` handles the backend: model run discovery, GRIB/NetCDF downloads, region cropping, ICON regridding, time interpolation, satellite downloads, and radiosonde verification.
- `GUI/` is the NiceGUI desktop app with a WebGL2/MapLibre plotter, analysis tools, formula builder, Figure Studio, and Python Script Studio.

## Features

- Download NWP data from GFS, GEFS, GEM/GEPS, ICON Global, ECMWF IFS/AIFS (deterministic & ensemble), and UKMO Global, plus GOES and EUMETSAT satellite imagery.
- Regrid unstructured ICON files to regular lat/lon NetCDF, interpolate forecast steps in time, or crop GRIB/NetCDF files to a bounding box.
- Interactive map viewer with scalar fields, contours, wind barbs/streamlines, ensemble spaghetti, Mercator/Polar projections, playback, and split-screen or multi-panel comparisons.
- Built-in Skew-T soundings, CAPE/CIN, hodographs, cross-sections, point meteograms, trajectories, N-D plots (like Hovmöller diagrams), and radiosonde skill verification.
- Custom derived fields via the formula builder or your own Python scripts (`NumPy`, `xarray`, `SciPy`), with PNG/GIF/MP4 export.

## Docs

- [GUI Guide](docs/gui-guide.md) — using the desktop app, analysis tools, formulas, presets, and Script Studio
- [Python Library Guide](docs/library.md) — using `MetPlot/` directly from Python and adding new models

## Running from Source

The repo is ahead of the old `0.1.2` package, so run from a checkout for the current library and GUI:

```sh
git clone https://github.com/mohameme7/metplot.git
cd metplot

conda create -n metplot -c conda-forge python=3.12 xarray cfgrib eccodes python-eccodes netcdf4 pandas cartopy numpy scipy matplotlib pillow beautifulsoup4 httpx requests
conda activate metplot
python -m pip install -e . --no-deps
```

To run the desktop app:

```sh
python -m pip install "nicegui>=3.16,<4" pywebview==5.4 customtkinter opencv-python-headless
python -m GUI.main
```

On Linux, `pywebview` also needs GTK3 and WebKit2GTK system packages (see [`.github/workflows/build.yml`](.github/workflows/build.yml) for the `apt` list).

## Building an Executable

```sh
python -m pip install pyinstaller
pyinstaller --clean --noconfirm main.spec
```

This writes the standalone build to `dist/MetPlot/`.

## Status

MetPlot is still in alpha. It is mainly developed and tested on Windows; Linux and macOS builds are compiled in CI and are experimental for now.

## License

MIT
