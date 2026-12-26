import io
import os
from pathlib import Path
import re

from MetPlot.Exceptions.downloader_exceptions import InvalidColorMapFormat, InvalidCoordinates
from MetPlot.utils.parsecpt import create_colormap, parse_cpt_string, read_file


def validate_coords(botlat, toplat, leftlon, rightlon) -> None:
    """Validate geographic bounding-box bounds and ordering."""
    if not (-90 <= botlat <= 90 and -90 <= toplat <= 90 and -180 <= leftlon <= 180 and -180 <= rightlon <= 180):
        raise InvalidCoordinates("Coordinates are out of bounds")
    if not (toplat > botlat and rightlon > leftlon):
        raise InvalidCoordinates("Invalid coordinate ordering")


def color_map_validator(colormap):
    """Validate and resolve a colormap name, CPT string, CPT path, file-like object, or Colormap."""
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    if isinstance(colormap, mcolors.Colormap):
        return colormap
    if isinstance(colormap, Path):
        if colormap.is_file():
            file_content = read_file(str(colormap))
            if is_cpt_format(file_content):
                return create_colormap(parse_cpt_string(file_content))
        raise InvalidColorMapFormat(f"Invalid CPT file path: {colormap}")
    if isinstance(colormap, str):
        if is_cpt_format(colormap):
            return create_colormap(parse_cpt_string(colormap))
        try:
            return plt.get_cmap(colormap)
        except ValueError:
            if os.path.isfile(colormap):
                file_content = read_file(colormap)
                if is_cpt_format(file_content):
                    return create_colormap(parse_cpt_string(file_content))
        raise InvalidColorMapFormat(f"Unknown or invalid colormap: {colormap!r}")
    if hasattr(colormap, "read") and callable(colormap.read):
        content = colormap.read()
        if isinstance(content, str) and is_cpt_format(content):
            return create_colormap(parse_cpt_string(content))
        raise InvalidColorMapFormat("Invalid CPT content in file-like object")
    raise InvalidColorMapFormat("Invalid Colormap format supplied")


def is_cpt_format(content: str) -> bool:
    """Return True when content contains one or more valid CPT color-stop lines."""
    range_line_pattern = re.compile(
        r"^\s*-?\d+(\.\d+)?\s+\d+\s+\d+\s+\d+\s+-?\d+(\.\d+)?\s+\d+\s+\d+\s+\d+\s*$"
    )
    special_line_pattern = re.compile(r"^\s*[BFN]\s+\d+\s+\d+\s+\d+\s*$")
    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    data_lines = [line for line in lines if not special_line_pattern.match(line)]
    return bool(data_lines) and all(
        range_line_pattern.match(line) or special_line_pattern.match(line)
        for line in lines
    )

