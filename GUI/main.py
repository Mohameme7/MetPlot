"""MetPlot GUI application entry point."""

import logging
import multiprocessing
import os
import sys

_gui_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(_gui_dir)
if not getattr(sys, "frozen", False) and _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)
if _gui_dir not in sys.path:
    sys.path.insert(0, _gui_dir)

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    _ecc_defs = os.path.join(sys._MEIPASS, "share", "eccodes", "definitions")
    if os.path.isdir(_ecc_defs):
        os.environ.setdefault("ECCODES_DEFINITION_PATH", _ecc_defs)
    for _ca in (
        os.path.join(sys._MEIPASS, "certifi", "cacert.pem"),
        os.path.join(sys._MEIPASS, "ssl", "cacert.pem"),
    ):
        if os.path.isfile(_ca):
            os.environ["SSL_CERT_FILE"] = _ca
            os.environ["REQUESTS_CA_BUNDLE"] = _ca
            break
    if sys.platform.startswith("linux"):
        _sys_typelib_dirs = [
            p
            for p in (
                "/usr/lib/x86_64-linux-gnu/girepository-1.0",
                "/usr/lib/aarch64-linux-gnu/girepository-1.0",
                "/usr/lib64/girepository-1.0",
                "/usr/lib/girepository-1.0",
            )
            if os.path.isdir(p)
        ]
        if _sys_typelib_dirs:
            _existing_gi = [p for p in os.environ.get("GI_TYPELIB_PATH", "").split(os.pathsep) if p]
            for _d in _sys_typelib_dirs:
                if _d not in _existing_gi:
                    _existing_gi.append(_d)
            os.environ["GI_TYPELIB_PATH"] = os.pathsep.join(_existing_gi)
        if os.path.isdir("/usr/share/X11/xkb"):
            os.environ.setdefault("XKB_CONFIG_ROOT", "/usr/share/X11/xkb")
        if os.path.isdir("/etc/fonts"):
            os.environ.setdefault("FONTCONFIG_PATH", "/etc/fonts")
            if os.path.isfile("/etc/fonts/fonts.conf"):
                os.environ.setdefault("FONTCONFIG_FILE", "/etc/fonts/fonts.conf")

if "--script-worker" in sys.argv:
    from script_worker import main as _script_worker_main

    sys.exit(_script_worker_main())

multiprocessing.freeze_support()

if multiprocessing.current_process().name == "MainProcess":
    multiprocessing.set_start_method("spawn", force=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    from nicegui import app, native, ui

    app.title = "MetPlot"

    # Register all pages & FastAPI routes
    import components.coords  # noqa: E402, F401
    import pages.download  # noqa: E402, F401
    import pages.home  # noqa: E402, F401
    import pages.misc  # noqa: E402, F401
    import pages.plot  # noqa: E402, F401
    import pages.process  # noqa: E402, F401
    import pages.verify  # noqa: E402, F401
    from state import plot_app_state, preset_store  # noqa: E402


    def _persist_plot_session_on_exit() -> None:
        """Flush the active /plot workspace snapshot to disk when MetPlot exits."""
        snap = None
        if callable(plot_app_state.active_snapshot_fn):
            try:
                snap = plot_app_state.active_snapshot_fn()
            except Exception:
                snap = None
        if snap is None:
            snap = plot_app_state.saved_session
        if isinstance(snap, dict) and (snap.get("loaded_files") or snap.get("layers")):
            try:
                preset_store.save_last_session(snap)
                files = snap.get("loaded_files") or []
                if files and isinstance(files[0], str):
                    preset_store.save_recent_session(files[0], snap)
            except Exception as exc:
                logging.warning("Failed to persist plot session on exit: %s", exc)


    app.on_shutdown(_persist_plot_session_on_exit)

    _NATIVE_PORT_START = 18080
    _NATIVE_PORT_END = 18999

    if "--smoke-test" in sys.argv:
        import cfgrib
        import eccodes
        from MetPlot.Variables import catalog_path

        _ = (cfgrib, eccodes)
        gfs_catalog = catalog_path("GFS", "MERGED_PARAMS.json")
        if not os.path.isfile(gfs_catalog):
            raise FileNotFoundError(f"Missing bundled catalog: {gfs_catalog}")
        port = native.find_open_port(start_port=_NATIVE_PORT_START, end_port=_NATIVE_PORT_END)
        logging.info("MetPlot smoke test OK (catalog=%s, port=%s)", gfs_catalog, port)
        sys.exit(0)

    if __name__ in {"__main__", "__mp_main__"}:
        ui.run(
            native=True,
            port=native.find_open_port(start_port=_NATIVE_PORT_START, end_port=_NATIVE_PORT_END),
            window_size=(1600, 900),
            favicon="⛈️",
            title="MetPlot",
            reload=False,
        )
