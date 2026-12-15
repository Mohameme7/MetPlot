from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Selection:
    hours: list
    variables: list
    levels: list
    run: str
    subregion: list | None = None
    queue: object = None
    size_var: object = None
    run_date: str = None
    members: list[str] | None = None


class WeatherModel(ABC):
    default_file_extension: str = ".grib2"
    decompress_bz2_chunks: bool = False

    @abstractmethod
    def build_urls(self, sel: Selection) -> list[str]: ...

    @abstractmethod
    def run_options(self) -> dict: ...

    @abstractmethod
    def forecast_hours(self, run_date, run) -> list: ...

    def member_options(self) -> dict[str, list[str] | None] | None:
        return None

    def postprocess(self, chunks: list[bytes]) -> list[bytes]:
        return chunks

    def can_stream_concat(self) -> bool:
        """Return True when downloaded chunks can be concatenated directly into the output file."""
        return (
            type(self).postprocess is WeatherModel.postprocess
            and type(self).assemble_files is WeatherModel.assemble_files
        )

    def assemble_files(
        self,
        chunk_paths: list[Path | None],
        output_path: str | Path,
        sel: Selection | None = None,
    ) -> bool:
        """Assemble downloaded chunk files on disk into output_path; return True if data was written."""
        from MetPlot.Downloader.FileHandler import GribCreation

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if type(self).postprocess is not WeatherModel.postprocess:
            raw = [
                p.read_bytes() if (p is not None and Path(p).is_file()) else b""
                for p in chunk_paths
            ]
            chunks = self.postprocess(raw)
            if not chunks or all(not c for c in chunks):
                return False
            GribCreation(chunks, str(out_path))
            return True

        has_any = any(p is not None and Path(p).is_file() for p in chunk_paths)
        if not has_any:
            return False
        GribCreation.merge_files(
            chunk_paths,
            out_path,
            decompress_bz2=self.decompress_bz2_chunks,
            unlink_sources=True,
        )
        return True

    def estimate_size(self, urls: list[str], sel: Selection) -> int:
        return 0

    def finalize(self, filename: str, sel: Selection) -> None:
        pass

    def expected_count(self, sel: Selection) -> int:
        return len(self.build_urls(sel))