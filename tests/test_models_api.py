from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import MetPlot
from MetPlot.Downloader.Parsers.ModelAbstract import Selection, WeatherModel


def test_list_models_ids_and_details():
    ids = MetPlot.list_models()
    assert "gfs" in ids
    assert "icon" in ids
    assert "ecmwf_ifs_0p25" in ids
    assert "ukmo" in ids

    specs = MetPlot.list_models(details=True)
    assert len(specs) == len(ids)
    assert all(isinstance(s, MetPlot.ModelSpec) for s in specs)


def test_get_model_spec_accepts_id_and_label():
    by_id = MetPlot.get_model_spec("ecmwf_ifs_0p25")
    by_label = MetPlot.get_model_spec("ECMWF IFS 0.25°")
    by_case = MetPlot.get_model_spec("ECMWF_IFS_0P25")
    assert by_id == by_label == by_case


def test_get_model_spec_unknown_raises_clear_error():
    with pytest.raises(KeyError, match="Available models:"):
        MetPlot.get_model_spec("not_a_real_model")


@pytest.mark.parametrize("model_id", MetPlot.list_models())
def test_load_catalog_for_every_registered_model(model_id: str):
    variables, levels = MetPlot.load_catalog(model_id)
    assert isinstance(variables, dict) and len(variables) > 0
    assert isinstance(levels, list) and len(levels) > 0


def test_get_model_instantiates_all_non_network_models():
    fake_resp = MagicMock(status_code=200, response_text=b"<html></html>", success=True)
    with patch("MetPlot.Downloader.RequestHandler.RequestClient.SendRequest", return_value=fake_resp):
        for model_id in MetPlot.list_models():
            if model_id == "gfs":
                parser = MetPlot.get_model("gfs", html=b"<html></html>")
            else:
                parser = MetPlot.get_model(model_id)
            assert isinstance(parser, WeatherModel)


def test_download_helper_runs_full_pipeline(tmp_path: Path):
    finalized: list[tuple[str, Selection]] = []

    class FakeModel(WeatherModel):
        def build_urls(self, sel: Selection):
            return ["https://example.test/a", "https://example.test/b"]

        def run_options(self):
            return {"20261213": ["00"]}

        def forecast_hours(self, run_date, run):
            return [0, 6]

        def postprocess(self, chunks):
            return [b"GRIB" + c for c in chunks]

        def finalize(self, filename, sel):
            finalized.append((filename, sel))

    sel = Selection(hours=[0, 6], variables=["t2m"], levels=[], run="00", run_date="20261213")
    out_file = tmp_path / "nested" / "test.grib2"

    def _fake_download_to_dir(dest_dir):
        p1 = Path(dest_dir) / "chunk_000000.part"
        p2 = Path(dest_dir) / "chunk_000001.part"
        p1.write_bytes(b"chunk1")
        p2.write_bytes(b"chunk2")
        return [p1, p2]

    fake_dl = MagicMock()
    fake_dl.__enter__.return_value = fake_dl
    fake_dl.download_to_dir.side_effect = _fake_download_to_dir

    with patch("MetPlot.Downloader.MemoryDownload.Downloader", return_value=fake_dl):
        result = MetPlot.download(FakeModel(), sel, out_file)

    assert result == out_file
    assert out_file.read_bytes() == b"GRIBchunk1GRIBchunk2"
    assert finalized == [(str(out_file), sel)]


def test_download_helper_streams_directly_for_standard_model(tmp_path: Path):
    finalized: list[tuple[str, Selection]] = []

    class StandardModel(WeatherModel):
        def build_urls(self, sel: Selection):
            return ["https://example.test/a", "https://example.test/b"]

        def run_options(self):
            return {"20261213": ["00"]}

        def forecast_hours(self, run_date, run):
            return [0, 6]

        def finalize(self, filename, sel):
            finalized.append((filename, sel))

    sel = Selection(hours=[0, 6], variables=["t2m"], levels=[], run="00", run_date="20261213")
    out_file = tmp_path / "streamed" / "test.grib2"

    def _fake_download_to_file(dest_path, **_kwargs):
        Path(dest_path).write_bytes(b"GRIB1GRIB2")
        return (2, 0)

    fake_dl = MagicMock()
    fake_dl.__enter__.return_value = fake_dl
    fake_dl.download_to_file.side_effect = _fake_download_to_file

    with patch("MetPlot.Downloader.MemoryDownload.Downloader", return_value=fake_dl):
        result = MetPlot.download(StandardModel(), sel, out_file)

    assert result == out_file
    assert out_file.read_bytes() == b"GRIB1GRIB2"
    assert finalized == [(str(out_file), sel)]


def test_download_helper_raises_on_failed_chunks_by_default(tmp_path: Path):
    class FakeModel(WeatherModel):
        def build_urls(self, sel: Selection):
            return ["https://example.test/a", "https://example.test/b"]

        def run_options(self):
            return {}

        def forecast_hours(self, run_date, run):
            return []

    sel = Selection(hours=[0], variables=["t2m"], levels=[], run="00", run_date="20261213")
    out_file = tmp_path / "fail.grib2"

    def _fake_partial_download(dest_path, **_kwargs):
        Path(dest_path).write_bytes(b"GRIBok")
        return (1, 1)

    fake_dl = MagicMock()
    fake_dl.__enter__.return_value = fake_dl
    fake_dl.download_to_file.side_effect = _fake_partial_download

    with patch("MetPlot.Downloader.MemoryDownload.Downloader", return_value=fake_dl):
        with pytest.raises(RuntimeError, match="1 of 2 download requests failed"):
            MetPlot.download(FakeModel(), sel, out_file)
    assert not out_file.exists()


def test_download_helper_raises_when_no_urls(tmp_path: Path):
    class EmptyModel(WeatherModel):
        def build_urls(self, sel: Selection):
            return []

        def run_options(self):
            return {}

        def forecast_hours(self, run_date, run):
            return []

    sel = Selection(hours=[], variables=[], levels=[], run="00", run_date="20261213")
    with pytest.raises(ValueError, match="no download URLs"):
        MetPlot.download(EmptyModel(), sel, tmp_path / "empty.grib2")
