# -*- mode: python ; coding: utf-8 -*-

import os
import sys
from pathlib import Path
import certifi
from PyInstaller.utils.hooks import collect_submodules, collect_data_files

project_root = Path(os.getcwd()).resolve()
gui_dir = project_root / 'GUI'

hiddenimports = []
hiddenimports += collect_submodules('pyproj')
hiddenimports += collect_submodules('nicegui')
hiddenimports += collect_submodules('matplotlib.backends')
hiddenimports += collect_submodules('cfgrib')
hiddenimports += collect_submodules('websockets')
if sys.platform.startswith('linux'):
    hiddenimports += collect_submodules('gi.overrides')
hiddenimports += [
    'eccodes',
    'gribapi',
    'xarray',
    'netCDF4',
    'cftime',
    'pandas',
    'cv2',
    'PIL',
    'modeldownloads',
    'MetPlot.models',
    'MetPlot.grids',
    'MetPlot.utils.grib64',
    'MetPlot.utils.grib_fast',
    'MetPlot.Downloader.satellite',
    'MetPlot.Downloader.Parsers.ukmo',
    'MetPlot.verification',
    'plotting_backend',
    'frame_worker',
    'playback_cache',
    'theme',
    'time_sync',
    'plotting',
    'plotting.colormaps',
    'plotting.projection',
    'plotting.coords',
    'plotting.dataset_manager',
    'plotting.derived',
    'plotting.trajectory',
    'plotting.frames',
    'plotting.export',
    'plotting.ws_server',
    'presets_and_formulas',
    'meteo_analysis',
    'figure_builder',
    'nd_plotter',
    'script_worker',
    'script_engine',
    'scipy.fft',
    'scipy.ndimage',
    'scipy.signal',
    'scipy.interpolate',
    'state',
    'components',
    'components.navbar',
    'components.coords',
    'components.theme_editor',
    'pages',
    'pages.home',
    'pages.download',
    'pages.satellite_panel',
    'pages.plot',
    'pages.plot_parts',
    'pages.plot_parts.routes',
    'pages.plot_parts.constants',
    'pages.plot_parts.gl_bridge',
    'pages.plot_parts.layers',
    'pages.plot_parts.sessions',
    'pages.plot_parts.ui_sidebar',
    'pages.plot_parts.ui_viewport',
    'pages.plot_parts.controller',
    'pages.plot_dialogs',
    'pages.studio_panel',
    'pages.nd_plot_dialog',
    'pages.script_dialog',
    'pages.analysis_dialogs',
    'pages.process',
    'pages.verify',
    'pages.misc',
]

datas = []
datas += collect_data_files('nicegui')
datas += collect_data_files('pyproj')
datas += collect_data_files('cfgrib')
datas += collect_data_files('eccodes')
datas += collect_data_files('certifi')
datas += [
    (certifi.where(), 'ssl'),
    (str(gui_dir / 'templates'), 'templates'),
    (str(gui_dir / 'script_worker.py'), '.'),
    (str(project_root / 'MetPlot' / 'Variables'), 'MetPlot/Variables'),
]

# OS-specific wgrib2 binaries / DLLs
wgrib_dir = project_root / 'MetPlot' / 'wgrib'
if sys.platform == 'win32':
    if (wgrib_dir / 'wgrib2.exe').exists():
        datas.append((str(wgrib_dir / 'wgrib2.exe'), 'MetPlot/wgrib'))
    for dll in wgrib_dir.glob('*.dll'):
        datas.append((str(dll), 'MetPlot/wgrib'))
else:
    if sys.platform.startswith('linux') and (wgrib_dir / 'wgrib2').exists():
        datas.append((str(wgrib_dir / 'wgrib2'), 'MetPlot/wgrib'))

# Bundle conda eccodes definitions if present so cfgrib works in frozen builds
prefix = Path(sys.prefix)
for rel in ('Library/share/eccodes', 'share/eccodes'):
    ecc_share = prefix / rel
    if ecc_share.is_dir():
        datas.append((str(ecc_share), 'share/eccodes'))
        break

a = Analysis(
    [str(gui_dir / 'main.py')],
    pathex=[str(project_root), str(gui_dir)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['pygrib'],
    noarchive=False,
    optimize=0,
)

if sys.platform.startswith('linux'):
    conda_lib = Path(sys.prefix) / 'lib'
    for ssl_lib in ('libcrypto.so.3', 'libssl.so.3'):
        candidate = conda_lib / ssl_lib
        if candidate.is_file():
            a.binaries = [b for b in a.binaries if Path(b[0]).name != ssl_lib]
            a.binaries.append((ssl_lib, str(candidate.resolve()), 'BINARY'))
    # Let Linux use system font/shaping libs so WebKit2GTK loads @font-face WOFF2 icons cleanly
    _linux_font_prefixes = ('libfontconfig', 'libfreetype', 'libharfbuzz', 'libraqm')
    a.binaries = [
        b for b in a.binaries
        if not Path(b[0]).name.startswith(_linux_font_prefixes)
    ]
    for _sys_raqm in (
        Path('/usr/lib/x86_64-linux-gnu/libraqm.so.0'),
        Path('/usr/lib/aarch64-linux-gnu/libraqm.so.0'),
        Path('/usr/lib64/libraqm.so.0'),
    ):
        if _sys_raqm.is_file():
            a.binaries.append(('libraqm.so.0', str(_sys_raqm.resolve()), 'BINARY'))
            break

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='MetPlot',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='MetPlot',
)
