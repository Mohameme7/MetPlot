"""MetPlot GUI application entry point."""

import logging
import multiprocessing
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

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

if "--script-worker" in sys.argv:
    from script_worker import main as _script_worker_main

    sys.exit(_script_worker_main())

multiprocessing.freeze_support()

if multiprocessing.current_process().name == "MainProcess":
    multiprocessing.set_start_method("spawn", force=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    from nicegui import app, ui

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

    if __name__ in {"__main__", "__mp_main__"}:
        ui.run(native=True, window_size=(1600, 900), favicon="⛈️", title="MetPlot", reload=False)
