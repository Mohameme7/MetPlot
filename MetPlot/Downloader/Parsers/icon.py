import bz2
import os
import re
import random
from collections import defaultdict
from itertools import product

from MetPlot.Downloader.FileHandler import crop_coords
from MetPlot.Downloader.Parsers.BaseParse import ModelParse
from bs4 import BeautifulSoup
import requests
from datetime import datetime, timezone
from typing import Literal
from MetPlot.Downloader.Parsers.ModelAbstract import WeatherModel, Selection
from MetPlot.Downloader.misc import fetch_sizes
from MetPlot.utils.coordinates import bbox_percent
from MetPlot.validators import validate_coords


class IconParse(ModelParse):
    BASE_URL = "https://opendata.dwd.de/weather/nwp/icon/grib/"
    RANDOM_VARS = ['alb_rad',
                   'h_ice','cape_con']  # specific single-level vars in case one does not exist,
                                        # good for extracting hours
    @staticmethod
    def find_text_between_element(label, html) -> str | None:
        soup = BeautifulSoup(html, "html.parser")
        tag = soup.find("a", string=re.compile(label))
        if tag is None:
            return None
        return tag.next_sibling

    def get_available_runs(self) -> dict:
        dates_and_runs = defaultdict(list)
        for run in ['00', '06', '12', '18']:
            try:
                req = requests.get(f"{self.BASE_URL}{run}/", timeout=10)
                if req.status_code != 200:
                    continue
                soup = BeautifulSoup(req.content, "html.parser")
                raw_date = None
                for rv in IconParse.RANDOM_VARS:
                    tag = soup.find("a", string=re.compile(rv))
                    if tag is not None and tag.next_sibling:
                        raw_date = str(tag.next_sibling)
                        break
                if not raw_date:
                    # Fallback: any directory link with a timestamp sibling
                    for tag in soup.find_all("a", href=True):
                        if tag["href"].endswith("/") and tag["href"] != "../" and tag.next_sibling:
                            cand = str(tag.next_sibling).strip()
                            if re.search(r"\d{2}-[A-Za-z]{3}-\d{4}", cand):
                                raw_date = cand
                                break
                if not raw_date:
                    continue
                # Extract 'DD Mon YYYY HH:MM' cleanly even if size column follows
                m_dt = re.search(r"(\d{2}-[A-Za-z]{3}-\d{4}\s+\d{2}:\d{2})", raw_date)
                date_str = m_dt.group(1).replace("-", " ") if m_dt else raw_date.replace("-", " ").strip()
                formatted_date = datetime.strptime(date_str, "%d %b %Y %H:%M").strftime("%Y%m%d")
                dates_and_runs[formatted_date].append(run)
            except Exception:
                continue
        return dates_and_runs

    def get_forecast_hours(self, run : Literal['00', '06', '12', '18'],):
        for random_var in IconParse.RANDOM_VARS:
            try:
                request = requests.get(f"{self.BASE_URL}{run}/{random_var}/", timeout=10)
                if request.status_code != 200:
                    continue
                parser = BeautifulSoup(request.content, "html.parser")
                found = False
                for element in parser.find_all('a', href=True):
                    match = re.search(r'_\d{10}_(\d+)_', element['href'])
                    if match:
                        found = True
                        yield match.group(1)
                if found:
                    return
            except Exception:
                continue

    """https://opendata.dwd.de/weather/nwp/icon/grib/18/alb_rad/
    icon_global_icosahedral_single-level_2025081218_052_ALB_RAD.grib2.bz2"""


    """https://opendata.dwd.de/weather/nwp/icon/grib/18/t/
    icon_global_icosahedral_pressure-level_2025081218_014_800_T.grib2.bz2"""
    @staticmethod
    def create_url(hour, run_time, run_date, typeoflevel, variable, level=None) -> str:
        if level:
          return (f"{IconParse.BASE_URL}/{run_time}/{variable}/"
                f"icon_global_icosahedral_{typeoflevel}_{run_date}{run_time}_{hour:03d}_{level}_{variable.upper()}"
                f".grib2.bz2")

        return (f"{IconParse.BASE_URL}/{run_time}/{variable}/"
                f"icon_global_icosahedral_{typeoflevel}_{run_date}{run_time}_{hour:03d}_{variable.upper()}"
                f".grib2.bz2")


class ICONUSE(IconParse, WeatherModel):
    def __init__(self, var_json: dict):
        super().__init__()
        self.content = var_json

    def _level_types_for(self, variables) -> list[str]:
        types = []
        for var in variables:
            for lvl in self.content[var]['levels']:
                m = re.findall(r"typeOfLevel\s*:\s*(\S+)", lvl)
                if m:
                    types.append(m[0])
        return types

    def build_urls(self, sel: Selection) -> list[str]:
        urls = []
        for variable in sel.variables:
            typeoflevel = None
            for lvl in self.content[variable]['levels']:
                m = re.findall(r"typeOfLevel\s*:\s*(\S+)", lvl)
                if m:
                    typeoflevel = m[0]
                    break
            if typeoflevel is None:
                continue
            for hour in sel.hours:
                if typeoflevel == "single-level":
                    urls.append(
                        self.create_url(int(hour), sel.run, sel.run_date,
                                        typeoflevel, variable, None)
                    )
                else:
                    for level in sel.levels:
                        urls.append(
                            self.create_url(int(hour), sel.run, sel.run_date,
                                            typeoflevel, variable, level)
                        )
        return urls

    def postprocess(self, chunks):
        return [bz2.decompress(c) for c in chunks]

    def estimate_size(self, urls, sel):
        return fetch_sizes(urls)

    def run_options(self):
        return dict(self.get_available_runs())

    def forecast_hours(self,run_date, run):
        return self.get_forecast_hours(run)