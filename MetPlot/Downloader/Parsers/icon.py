import bz2
import re
from collections import defaultdict
from typing import Literal
from urllib.parse import unquote

import requests
from bs4 import BeautifulSoup

from MetPlot.Downloader.misc import fetch_sizes
from MetPlot.Downloader.Parsers.BaseParse import ModelParse
from MetPlot.Downloader.Parsers.ModelAbstract import Selection, WeatherModel


class IconParse(ModelParse):
    """Parser for DWD OpenData ICON Global (v1 directory layout)."""

    BASE_URL = "https://opendata.dwd.de/weather/nwp/v1/m/icon/p/"
    RANDOM_VARS = [
        "ALB_RAD",
        "ASOB_S_CS",
        "T_2M",
        "PMSL",
        "CAPE_CON",
    ]

    _RUN_DIR_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):00/?$")
    _STEP_FILE_RE = re.compile(r"^PT(\d+)H00M\.grib2$", re.IGNORECASE)

    @staticmethod
    def _format_run_dir(run_date: str, run_time: str) -> str:
        """Format a run date (YYYYMMDD or YYYY-MM-DD) and cycle hour into a DWD v1 run directory name."""
        clean_date = str(run_date).strip()
        if len(clean_date) == 8 and clean_date.isdigit():
            date_iso = f"{clean_date[:4]}-{clean_date[4:6]}-{clean_date[6:8]}"
        else:
            date_iso = clean_date
        run_hh = f"{int(str(run_time).strip()):02d}"
        return f"{date_iso}T{run_hh}%3A00"

    @staticmethod
    def find_text_between_element(label, html) -> str | None:
        soup = BeautifulSoup(html, "html.parser")
        tag = soup.find("a", string=re.compile(label))
        if tag is None:
            return None
        return tag.next_sibling

    def get_available_runs(self) -> dict[str, list[str]]:
        """Return mapping of YYYYMMDD -> available run cycle strings (e.g. ['00', '06', '12', '18'])."""
        dates_and_runs: dict[str, list[str]] = defaultdict(list)
        base = self.BASE_URL.rstrip("/")
        for var in self.RANDOM_VARS:
            try:
                req = requests.get(f"{base}/{var}/r/", timeout=10)
                sc = getattr(req, "status_code", 200)
                if isinstance(sc, int) and sc >= 400:
                    continue
                soup = BeautifulSoup(req.content, "html.parser")
                for tag in soup.find_all("a", href=True):
                    href = unquote(tag["href"]).strip()
                    m = self._RUN_DIR_RE.match(href)
                    if not m:
                        continue
                    date_key = f"{m.group(1)}{m.group(2)}{m.group(3)}"
                    run_hh = m.group(4)
                    if run_hh not in dates_and_runs[date_key]:
                        dates_and_runs[date_key].append(run_hh)
                if dates_and_runs:
                    return dates_and_runs
            except Exception:
                continue
        return dates_and_runs

    def get_forecast_hours(
        self,
        run: Literal["00", "06", "12", "18"] | str,
        run_date: str | None = None,
    ):
        """Yield available zero-padded forecast hour strings (e.g. '000', '001', ..., '120')."""
        run_hh = f"{int(str(run).strip()):02d}"
        if not run_date:
            runs_map = self.get_available_runs()
            for date_key in sorted(runs_map.keys(), reverse=True):
                if run_hh in runs_map[date_key]:
                    run_date = date_key
                    break
        if not run_date:
            return

        run_dir = self._format_run_dir(run_date, run_hh)
        base = self.BASE_URL.rstrip("/")
        for random_var in self.RANDOM_VARS:
            try:
                request = requests.get(f"{base}/{random_var}/r/{run_dir}/s/", timeout=10)
                request.raise_for_status()
                parser = BeautifulSoup(request.content, "html.parser")
                found = False
                for element in parser.find_all("a", href=True):
                    href = unquote(element["href"]).strip()
                    match = self._STEP_FILE_RE.match(href)
                    if match:
                        found = True
                        yield match.group(1)
                if found:
                    return
            except Exception:
                continue

    @staticmethod
    def create_url(hour, run_time, run_date, typeoflevel, variable, level=None) -> str:
        """Build a DWD OpenData v1 GRIB2 URL for an ICON Global variable."""
        base = IconParse.BASE_URL.rstrip("/")
        var_upper = str(variable).upper()
        run_dir = IconParse._format_run_dir(run_date, run_time)
        step = f"PT{int(hour):03d}H00M.grib2"

        if level is not None and str(level).strip() != "":
            if typeoflevel == "pressure-level":
                lv1 = int(round(float(level) * 100))
                return f"{base}/{var_upper}/lvt1/100/lv1/{lv1}/r/{run_dir}/s/{step}"
            if typeoflevel == "model-level":
                lv1 = int(level)
                return f"{base}/{var_upper}/lvt1/150/lv1/{lv1}/r/{run_dir}/s/{step}"
            if typeoflevel == "soil-level":
                return f"{base}/{var_upper}/lvt1/106/lv1/{level}/r/{run_dir}/s/{step}"
            lv1 = int(round(float(level) * 100))
            return f"{base}/{var_upper}/lvt1/100/lv1/{lv1}/r/{run_dir}/s/{step}"

        return f"{base}/{var_upper}/r/{run_dir}/s/{step}"


class ICONUSE(IconParse, WeatherModel):
    decompress_bz2_chunks: bool = True

    def __init__(self, var_json: dict):
        super().__init__()
        self.content = var_json

    def can_stream_concat(self) -> bool:
        """ICON chunks stream directly to the output file with on-the-fly bz2 decompression."""
        return True

    def _level_types_for(self, variables) -> list[str]:
        types = []
        for var in variables:
            entry = self.content.get(var) or self.content.get(var.lower())
            if not entry:
                continue
            for lvl in entry["levels"]:
                m = re.findall(r"typeOfLevel\s*:\s*(\S+)", lvl)
                if m:
                    types.append(m[0])
        return types

    def build_urls(self, sel: Selection) -> list[str]:
        urls = []
        for variable in sel.variables:
            entry = self.content.get(variable) or self.content.get(variable.lower())
            if not entry:
                continue
            typeoflevel = None
            for lvl in entry["levels"]:
                m = re.findall(r"typeOfLevel\s*:\s*(\S+)", lvl)
                if m:
                    typeoflevel = m[0]
                    break
            if typeoflevel is None:
                continue
            for hour in sel.hours:
                if typeoflevel == "single-level":
                    urls.append(
                        self.create_url(
                            int(hour),
                            sel.run,
                            sel.run_date,
                            typeoflevel,
                            variable,
                            None,
                        )
                    )
                else:
                    for level in sel.levels:
                        urls.append(
                            self.create_url(
                                int(hour),
                                sel.run,
                                sel.run_date,
                                typeoflevel,
                                variable,
                                level,
                            )
                        )
        return urls

    def postprocess(self, chunks):
        """Return GRIB2 bytes directly (decompressing legacy bz2 chunks only if present)."""
        return [bz2.decompress(c) if c.startswith(b"BZh") else c for c in chunks]

    def estimate_size(self, urls, sel):
        return fetch_sizes(urls)

    def run_options(self):
        return dict(self.get_available_runs())

    def forecast_hours(self, run_date, run):
        return self.get_forecast_hours(run, run_date=run_date)