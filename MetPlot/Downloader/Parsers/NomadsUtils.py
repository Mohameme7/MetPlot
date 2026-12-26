# The nomads NCEP Website has no real API,
# And it has the worst request error handling ever and thus this forces me to parse its html content to get what I need
import requests
from MetPlot.Downloader.Parsers.ModelAbstract import WeatherModel, Selection
from MetPlot.Downloader.misc import fetch_sizes
from MetPlot.utils.coordinates import bbox_percent
from MetPlot.validators import validate_coords
from MetPlot.Downloader.Parsers.BaseParse import ModelParse
from bs4 import BeautifulSoup
import urllib.parse




class NomadsParse(ModelParse):
    FORECAST_FILE_ENDS_WITH = '.pgrb2.0p25'
    BASEURL = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"
    """Parses info from NOMADS Website about available runs and so on, and allows you to optionally create 
    download links from the model
    """

    def __init__(self, html=None):
        self.parser = BeautifulSoup(html,'html.parser')

    def CheckContent(self, text) -> bool:
        # Will be mainly used to parse errors, since nomads is a bit stupid and returns wrong status codes
        """Checks if wanted text exists in the html
        :param text: text to check
        :type text: str
        :returns bool: True or False
        """
        return text in self.parser.get_text()

    def get_available_runs(self) -> dict:
        """Parses the website html to see the current available runs and the today's available runs, eg: 06z,00z
        :returns Tuple[List, List] : Dates, times
        """

        dates = [span.text.strip('.gfs') for span in self.parser.select('div.col_1 span.selectable span')]
        times = [span.text for span in self.parser.select('div.col_2 span.selectable span')]
        runs = {}
        for date in dates:
            if date == dates[0]:
                runs[date] = times  # If the date is today only return runs that already happens
            else:
                runs[date] = ['00', '06', '12', '18']  # If the date is anything before today return all runs
        return runs

    def get_forecast_hours(self,run, run_date) -> list:
        """Gets the Current Forecast hours of a run, eg: 06z has 120 hours till now
        :returns list: Available Forecast hours
        """

        available_runs = self.get_available_runs()
        most_recent_date = next(iter(available_runs))
        if run_date == most_recent_date and run == available_runs[most_recent_date][0]:

         options = self.parser.select('#file_selector option')
         forecast_hours = []

         for option in options:
            base_value = '.'.join(option['value'].split('.')[:-1])

            if base_value.endswith(self.FORECAST_FILE_ENDS_WITH):
                fhour = option['value'].split('.')[-1][1:]
                if fhour.isdigit():
                  forecast_hours.append(int(fhour))
         return forecast_hours

        return list(range(0, 121, 1)) + list(range(123, 385, 3))

    @staticmethod
    def create_url(hour, run_date, run_time, variables: list , levels: list ,
                 subregion: list) -> str:
        """Create a NOMADS GFS GRIB-filter download URL."""
        rt_raw = str(run_time).strip()
        rt_fmt = f"{int(rt_raw):02d}" if rt_raw.isdigit() else rt_raw
        urlparams = {
            'dir': f"/gfs.{run_date}/{rt_fmt}/atmos",
            'file': f"gfs.t{rt_fmt}z.pgrb2.0p25.f{int(hour):03d}",
        }
        for var in variables:
            urlparams[f'var_{var.strip()}'] = 'on'

        for level in levels:
            lvl_clean = str(level).strip().replace(" ", "_")
            if lvl_clean and not lvl_clean.startswith("lev_"):
                lvl_clean = f"lev_{lvl_clean}"
            if lvl_clean:
                urlparams[lvl_clean] = 'on'

        if subregion and len(subregion) == 4:
            top, bottom, left, right = [float(x) for x in subregion]
            if left > right:
                if not (-90 <= bottom < top <= 90 and -180 <= left <= 180 and -180 <= right <= 180):
                    validate_coords(bottom, top, left, right)
                right_nomads = right + 360.0
            else:
                validate_coords(bottom, top, left, right)
                right_nomads = right
            urlparams['subregion'] = ''
            urlparams['toplat'] = subregion[0]
            urlparams['leftlon'] = subregion[2]
            urlparams['rightlon'] = right_nomads if left > right else subregion[3]
            urlparams['bottomlat'] = subregion[1]
        query_string = urllib.parse.urlencode(urlparams)
        url = f"{NomadsParse.BASEURL}?{query_string}".replace('+', '_')

        return url


class GFSUSE(NomadsParse, WeatherModel):
    def __init__(self,content):
        super().__init__(content)
    def build_urls(self, sel: Selection) -> list[str]:
        urls = []
        for hour in sel.hours:
            urls.append(NomadsParse.create_url(hour,
                                               sel.run_date, sel.run, sel.variables, sel.levels,
                                               sel.subregion))
        return urls

    def estimate_size(self, urls, sel: Selection) -> int:
        size = fetch_sizes(urls)
        return size * bbox_percent(*sel.subregion) if sel.subregion else size


    def run_options(self) -> dict:
        return self.get_available_runs()

    def forecast_hours(self, run_date, run) -> list:
        return self.get_forecast_hours(run,run_date)


class GEFSParse(ModelParse):
    """Parser for NOAA GEFS via the NOMADS GRIB filter (0.50° primary atmos & 0.25° surface)."""

    ALL_MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]

    PRODUCTS = {
        "0P50": {
            "ds": "gefs_atmos_0p50a",
            "cgi": "https://nomads.ncep.noaa.gov/cgi-bin/filter_gefs_atmos_0p50a.pl",
            "dir_sub": "pgrb2ap5",
            "file_mid": "pgrb2a.0p50",
            "default_hours": list(range(0, 241, 3)) + list(range(246, 385, 6)),
        },
        "0P50A": {
            "ds": "gefs_atmos_0p50a",
            "cgi": "https://nomads.ncep.noaa.gov/cgi-bin/filter_gefs_atmos_0p50a.pl",
            "dir_sub": "pgrb2ap5",
            "file_mid": "pgrb2a.0p50",
            "default_hours": list(range(0, 241, 3)) + list(range(246, 385, 6)),
        },
        "0P25": {
            "ds": "gefs_atmos_0p25s",
            "cgi": "https://nomads.ncep.noaa.gov/cgi-bin/filter_gefs_atmos_0p25s.pl",
            "dir_sub": "pgrb2sp25",
            "file_mid": "pgrb2s.0p25",
            "default_hours": list(range(0, 241, 3)),
        },
        "0P25S": {
            "ds": "gefs_atmos_0p25s",
            "cgi": "https://nomads.ncep.noaa.gov/cgi-bin/filter_gefs_atmos_0p25s.pl",
            "dir_sub": "pgrb2sp25",
            "file_mid": "pgrb2s.0p25",
            "default_hours": list(range(0, 241, 3)),
        },
    }

    def __init__(self, product: str = "0P50", html: bytes | str | None = None):
        key = product.upper().replace("-", "_").replace(" ", "_")
        if key not in self.PRODUCTS:
            raise ValueError(f"GEFS product '{product}' not supported. Choose from {list(self.PRODUCTS)}")
        self.product_key = key
        self.product_cfg = self.PRODUCTS[key]
        self._parser: BeautifulSoup | None = BeautifulSoup(html, "html.parser") if html is not None else None

    def _ensure_parser(self) -> BeautifulSoup:
        if self._parser is None:
            url = f"https://nomads.ncep.noaa.gov/gribfilter.php?ds={self.product_cfg['ds']}"
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            self._parser = BeautifulSoup(resp.content, "html.parser")
        return self._parser

    def get_available_runs(self) -> dict[str, list[str]]:
        """Parses NOMADS GEFS filter HTML for available dates and cycles."""
        soup = self._ensure_parser()
        dates = [
            span.text.replace("gefs.", "").strip()
            for span in soup.select("div.col_1 span.selectable span")
            if span.text.strip()
        ]
        times = [
            span.text.strip()
            for span in soup.select("div.col_2 span.selectable span")
            if span.text.strip()
        ]
        runs: dict[str, list[str]] = {}
        for idx, date in enumerate(dates):
            runs[date] = list(times) if idx == 0 and times else ["00", "06", "12", "18"]
        return runs

    def get_forecast_hours(self, run: str, run_date: str) -> list[int]:
        """Returns available forecast hours for the selected GEFS run."""
        available_runs = self.get_available_runs()
        if available_runs:
            most_recent_date = next(iter(available_runs))
            recent_cycles = available_runs[most_recent_date]
            if str(run_date) == most_recent_date and recent_cycles and str(run) == recent_cycles[0]:
                soup = self._ensure_parser()
                hours: set[int] = set()
                for option in soup.select("#file_selector option"):
                    val = str(option.get("value", ""))
                    if not val.startswith("gec00."):
                        continue
                    tail = val.rsplit(".", 1)[-1]
                    if tail.startswith("f") and tail[1:].isdigit():
                        hours.add(int(tail[1:]))
                if hours:
                    return sorted(hours)
        return list(self.product_cfg["default_hours"])

    def create_url(
        self,
        hour: int | str,
        run_date: str,
        run_time: str,
        variables: list[str],
        levels: list[str],
        subregion: list | None = None,
        member: str = "gec00",
    ) -> str:
        """Creates a NOMADS GRIB filter URL for one GEFS member and forecast hour."""
        f_run = f"{int(run_time):02d}"
        h_int = int(hour)
        urlparams: dict[str, object] = {
            "dir": f"/gefs.{run_date}/{f_run}/atmos/{self.product_cfg['dir_sub']}",
            "file": f"{member}.t{f_run}z.{self.product_cfg['file_mid']}.f{h_int:03d}",
        }
        for var in variables:
            v = str(var).strip()
            if v:
                urlparams[f"var_{v}"] = "on"

        for level in levels:
            lv = str(level).strip()
            if not lv:
                continue
            key = lv if lv.startswith("lev_") else f"lev_{lv}"
            urlparams[key] = "on"

        if subregion and len(subregion) == 4:
            top, bottom, left, right = subregion
            urlparams["subregion"] = ""
            urlparams["toplat"] = top
            urlparams["bottomlat"] = bottom
            urlparams["leftlon"] = left
            urlparams["rightlon"] = right

        query_string = urllib.parse.urlencode(urlparams)
        return f"{self.product_cfg['cgi']}?{query_string}".replace("+", "_")


class GEFSUSE(GEFSParse, WeatherModel):
    """WeatherModel implementation for NOAA GEFS via the NOMADS GRIB filter."""

    def __init__(self, product: str = "0P50", content: bytes | str | None = None):
        super().__init__(product=product, html=content)

    def member_options(self) -> dict[str, list[str] | None]:
        return {
            "All Members (gec00 + gep01–30)": None,
            "Ensemble Mean (geavg)": ["geavg"],
            "Ensemble Spread (gespr)": ["gespr"],
            "Control Only (gec00)": ["gec00"],
            "Control + First 10 (gec00, gep01–10)": ["gec00"] + [f"gep{i:02d}" for i in range(1, 11)],
        }

    def build_urls(self, sel: Selection) -> list[str]:
        members = list(sel.members) if sel.members else list(self.ALL_MEMBERS)
        urls: list[str] = []
        for hour in sel.hours:
            for member in members:
                urls.append(
                    self.create_url(
                        hour=hour,
                        run_date=sel.run_date,
                        run_time=sel.run,
                        variables=sel.variables,
                        levels=sel.levels,
                        subregion=sel.subregion,
                        member=member,
                    )
                )
        return urls

    def estimate_size(self, urls: list[str], sel: Selection) -> int:
        size = fetch_sizes(urls)
        return int(size * bbox_percent(*sel.subregion)) if sel.subregion else size

    def run_options(self) -> dict[str, list[str]]:
        return self.get_available_runs()

    def forecast_hours(self, run_date: str, run: str) -> list[int]:
        return self.get_forecast_hours(run, run_date)


