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

if __name__ in {"__main__", "__mp_main__"}:
    ui.run(native=True, window_size=(1600, 900), favicon="⛈️", title="MetPlot", reload=False)
