"""Built-in colormaps, CPT parsing, and colormap editor helpers."""

from __future__ import annotations

import re
from typing import Any

BUILTIN_COLORMAPS: dict[str, list[list[float]]] = {
    "Turbo": [
        [0.00, 48, 18, 59], [0.10, 69, 91, 205], [0.20, 62, 155, 254],
        [0.30, 24, 215, 203], [0.40, 72, 248, 130], [0.50, 164, 252, 60],
        [0.60, 226, 220, 56], [0.70, 254, 163, 49], [0.80, 239, 89, 17],
        [0.90, 194, 36, 3], [1.00, 122, 4, 3],
    ],
    "Viridis": [
        [0.00, 68, 1, 84], [0.13, 72, 40, 120], [0.25, 62, 74, 137],
        [0.38, 49, 104, 142], [0.50, 38, 130, 142], [0.63, 31, 158, 137],
        [0.75, 53, 183, 121], [0.88, 109, 205, 89], [1.00, 253, 231, 37],
    ],
    "Plasma": [
        [0.00, 13, 8, 135], [0.14, 75, 3, 161], [0.29, 125, 3, 168],
        [0.43, 168, 34, 150], [0.57, 203, 70, 121], [0.71, 229, 107, 93],
        [0.86, 248, 148, 65], [1.00, 240, 249, 33],
    ],
    "Inferno": [
        [0.00, 0, 0, 4], [0.14, 40, 11, 84], [0.29, 101, 21, 110],
        [0.43, 159, 42, 99], [0.57, 212, 72, 66], [0.71, 245, 125, 21],
        [0.86, 250, 193, 39], [1.00, 252, 255, 164],
    ],
    "Coolwarm": [
        [0.00, 59, 76, 192], [0.17, 103, 136, 238], [0.33, 154, 186, 254],
        [0.50, 221, 221, 221], [0.67, 246, 183, 156], [0.83, 226, 105, 82],
        [1.00, 180, 4, 38],
    ],
    "RdBu_r (Temp)": [
        [0.00, 5, 48, 97], [0.125, 33, 102, 172], [0.25, 67, 147, 195],
        [0.375, 146, 197, 222], [0.50, 247, 247, 247], [0.625, 244, 165, 130],
        [0.75, 214, 96, 77], [0.875, 178, 24, 43], [1.00, 103, 0, 31],
    ],
    "Rainbow / Jet": [
        [0.00, 0, 0, 128], [0.15, 0, 0, 255], [0.35, 0, 255, 255],
        [0.50, 0, 255, 0], [0.65, 255, 255, 0], [0.85, 255, 0, 0],
        [1.00, 128, 0, 0],
    ],
    "Blues (Precip)": [
        [0.00, 247, 251, 255], [0.20, 198, 219, 239], [0.40, 107, 174, 214],
        [0.60, 33, 113, 181], [0.80, 8, 69, 148], [1.00, 8, 30, 85],
    ],
    "YlGnBu": [
        [0.00, 255, 255, 217], [0.20, 199, 233, 180], [0.40, 65, 182, 196],
        [0.60, 29, 145, 192], [0.80, 34, 94, 168], [1.00, 8, 29, 88],
    ],
    "Spectral_r": [
        [0.00, 94, 79, 162], [0.14, 50, 136, 189], [0.29, 102, 194, 165],
        [0.43, 171, 221, 164], [0.57, 254, 224, 139], [0.71, 253, 174, 97],
        [0.86, 244, 109, 67], [1.00, 158, 1, 66],
    ],
    "NWS Reflectivity": [
        [0.00, 4, 233, 231], [0.12, 1, 159, 244], [0.24, 3, 0, 244],
        [0.36, 2, 253, 2], [0.48, 1, 197, 1], [0.58, 0, 142, 0],
        [0.68, 253, 248, 2], [0.76, 229, 188, 0], [0.84, 253, 149, 0],
        [0.90, 253, 0, 0], [0.95, 212, 0, 0], [1.00, 248, 0, 253],
    ],
    "Ember & Ice (Glow)": [
        [0.00, 232, 249, 255], [0.12, 118, 212, 255], [0.26, 24, 134, 230],
        [0.40, 4, 42, 92], [0.50, 0, 0, 0],
        [0.60, 74, 28, 3], [0.74, 204, 102, 14], [0.88, 251, 186, 58],
        [1.00, 255, 249, 224],
    ],
    "Solar Ember (Glow)": [
        [0.00, 0, 0, 0], [0.18, 56, 18, 2], [0.40, 168, 66, 8],
        [0.62, 238, 138, 22], [0.82, 254, 206, 86], [1.00, 255, 250, 228],
    ],
    "Arctic Glow": [
        [0.00, 0, 0, 0], [0.18, 4, 34, 78], [0.42, 12, 108, 198],
        [0.68, 56, 186, 248], [0.86, 166, 232, 255], [1.00, 240, 251, 255],
    ],
    "IR Enhanced (Cloud Tops °C)": [
        [0.00, 15, 15, 20], [0.06, 245, 245, 255], [0.12, 165, 20, 190],
        [0.20, 220, 20, 45], [0.28, 250, 125, 15], [0.36, 250, 235, 30],
        [0.44, 40, 200, 65], [0.52, 20, 195, 235], [0.60, 25, 85, 220],
        [0.68, 230, 230, 235], [0.84, 115, 115, 120], [1.00, 18, 18, 22],
    ],
    "Water Vapor (WV °C)": [
        [0.00, 245, 252, 255], [0.18, 130, 225, 250], [0.36, 45, 135, 225],
        [0.52, 155, 175, 195], [0.68, 135, 110, 75], [0.84, 92, 58, 24],
        [1.00, 38, 18, 8],
    ],
}


def reverse_cmap_stops(stops: list[list[float]]) -> list[list[float]]:
    """Return a reversed copy of normalized [t, r, g, b] colormap stops sorted ascending by t."""
    if not stops:
        return []
    flipped = [
        [round(max(0.0, min(1.0, 1.0 - float(s[0]))), 6), float(s[1]), float(s[2]), float(s[3])]
        for s in reversed(stops)
    ]
    flipped.sort(key=lambda item: item[0])
    return flipped


def cmap_stops_to_css_gradient(
    stops: list[list[float]],
    reverse: bool = False,
    angle_deg: int = 90,
) -> str:
    """Convert normalized [t, r, g, b] colormap stops into a CSS linear-gradient string."""
    if not stops:
        return f"linear-gradient({int(angle_deg)}deg, #334155, #94a3b8)"
    ordered = reverse_cmap_stops(stops) if reverse else stops
    parts: list[str] = []
    for entry in ordered:
        pct = max(0.0, min(100.0, float(entry[0]) * 100.0))
        r = max(0, min(255, int(round(float(entry[1])))))
        g = max(0, min(255, int(round(float(entry[2])))))
        b = max(0, min(255, int(round(float(entry[3])))))
        parts.append(f"rgb({r}, {g}, {b}) {pct:.2f}%")
    return f"linear-gradient({int(angle_deg)}deg, {', '.join(parts)})"


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert a #RRGGBB hex string into an (r, g, b) integer tuple in 0..255."""
    raw = str(hex_color or "#ffffff").strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    if len(raw) != 6:
        return (255, 255, 255)
    try:
        return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))
    except ValueError:
        return (255, 255, 255)


def _rgb_to_hex(r: float, g: float, b: float) -> str:
    """Convert RGB channels in 0..255 into a lowercase #rrggbb hex string."""
    ri = max(0, min(255, int(round(float(r)))))
    gi = max(0, min(255, int(round(float(g)))))
    bi = max(0, min(255, int(round(float(b)))))
    return f"#{ri:02x}{gi:02x}{bi:02x}"


def build_stops_from_editor(
    points: list[dict[str, Any]],
    mode: str = "smooth",
) -> tuple[list[list[float]], float, float]:
    """Convert editor stops [{value, color}] into normalized [t, r, g, b] stops for smooth or discrete mode."""
    cleaned: list[tuple[float, int, int, int]] = []
    for pt in points:
        try:
            val = float(pt.get("value", 0.0))
        except (TypeError, ValueError):
            continue
        r, g, b = _hex_to_rgb(str(pt.get("color", "#ffffff")))
        cleaned.append((val, r, g, b))

    if len(cleaned) < 2:
        raise ValueError("At least two color stops are required.")

    cleaned.sort(key=lambda item: item[0])
    vmin = cleaned[0][0]
    vmax = cleaned[-1][0]
    span = (vmax - vmin) if vmax > vmin else 1.0

    stops: list[list[float]] = []
    if str(mode).lower() == "discrete":
        for idx in range(len(cleaned) - 1):
            z0, r0, g0, b0 = cleaned[idx]
            z1 = cleaned[idx + 1][0]
            t0 = round(max(0.0, min(1.0, (z0 - vmin) / span)), 6)
            t1 = round(max(0.0, min(1.0, (z1 - vmin) / span)), 6)
            stops.append([t0, float(r0), float(g0), float(b0)])
            stops.append([t1, float(r0), float(g0), float(b0)])
    else:
        for z, r, g, b in cleaned:
            t = round(max(0.0, min(1.0, (z - vmin) / span)), 6)
            stops.append([t, float(r), float(g), float(b)])

    return stops, vmin, vmax


def generate_cpt_text(points: list[dict[str, Any]], mode: str = "smooth") -> str:
    """Serialize editor color stops into GMT/GRASS .cpt format in smooth or discrete mode."""
    cleaned: list[tuple[float, int, int, int]] = []
    for pt in points:
        try:
            val = float(pt.get("value", 0.0))
        except (TypeError, ValueError):
            continue
        r, g, b = _hex_to_rgb(str(pt.get("color", "#ffffff")))
        cleaned.append((val, r, g, b))

    if len(cleaned) < 2:
        raise ValueError("At least two color stops are required to export CPT.")

    cleaned.sort(key=lambda item: item[0])
    mode_norm = "discrete" if str(mode).lower() == "discrete" else "smooth"
    lines = [
        "# MetPlot CPT",
        "# COLOR_MODEL = RGB",
        f"# MODE = {mode_norm}",
    ]
    for idx in range(len(cleaned) - 1):
        z0, r0, g0, b0 = cleaned[idx]
        z1, r1, g1, b1 = cleaned[idx + 1]
        if mode_norm == "discrete":
            lines.append(f"{z0:g} {r0} {g0} {b0} {z1:g} {r0} {g0} {b0}")
        else:
            lines.append(f"{z0:g} {r0} {g0} {b0} {z1:g} {r1} {g1} {b1}")
    return "\n".join(lines) + "\n"


def stops_to_editor_points(
    stops: list[list[float]],
    vmin: float = 0.0,
    vmax: float = 100.0,
) -> tuple[list[dict[str, Any]], str]:
    """Convert normalized colormap stops into editable [{value, color}] points and auto-detect smooth vs discrete."""
    if not stops:
        return (
            [
                {"value": float(vmin), "color": "#0000ff"},
                {"value": float(vmin + (vmax - vmin) * 0.5), "color": "#00ff00"},
                {"value": float(vmax), "color": "#ff0000"},
            ],
            "smooth",
        )

    span = (float(vmax) - float(vmin)) if float(vmax) > float(vmin) else 100.0
    base_min = float(vmin)

    is_discrete = False
    if len(stops) >= 4 and len(stops) % 2 == 0:
        flat_bands = 0
        for i in range(0, len(stops), 2):
            s0, s1 = stops[i], stops[i + 1]
            same_rgb = (
                abs(float(s0[1]) - float(s1[1])) < 0.5
                and abs(float(s0[2]) - float(s1[2])) < 0.5
                and abs(float(s0[3]) - float(s1[3])) < 0.5
            )
            if same_rgb and float(s1[0]) >= float(s0[0]):
                flat_bands += 1
        if flat_bands == len(stops) // 2:
            is_discrete = True

    points: list[dict[str, Any]] = []
    if is_discrete:
        for i in range(0, len(stops), 2):
            s0 = stops[i]
            val = round(base_min + float(s0[0]) * span, 4)
            points.append({"value": val, "color": _rgb_to_hex(s0[1], s0[2], s0[3])})
        last = stops[-1]
        last_val = round(base_min + float(last[0]) * span, 4)
        points.append({"value": last_val, "color": _rgb_to_hex(last[1], last[2], last[3])})
        return points, "discrete"

    seen_t: set[float] = set()
    for s in stops:
        t_val = round(float(s[0]), 6)
        if t_val in seen_t:
            continue
        seen_t.add(t_val)
        val = round(base_min + t_val * span, 4)
        points.append({"value": val, "color": _rgb_to_hex(s[1], s[2], s[3])})
    if len(points) < 2:
        points.append({"value": round(base_min + span, 4), "color": points[0]["color"] if points else "#ffffff"})
    return points, "smooth"


def _parse_rgb_token(tokens: list[str]) -> tuple[float, float, float] | None:
    """Parse either 'r/g/b' or three separate 'r', 'g', 'b' tokens."""
    if len(tokens) == 1 and "/" in tokens[0]:
        parts = tokens[0].split("/")
        if len(parts) == 3:
            return float(parts[0]), float(parts[1]), float(parts[2])
    elif len(tokens) == 3:
        return float(tokens[0]), float(tokens[1]), float(tokens[2])
    return None


def parse_cpt_text(cpt_text: str, name: str = "Custom CPT") -> dict[str, Any]:
    """Parse a GMT/GRASS .cpt file into normalized stops + native z-bounds (no matplotlib)."""
    raw_points: list[tuple[float, float, float, float]] = []

    for raw_line in cpt_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line[0] in ("B", "F", "N", "b", "f", "n") and (len(line) == 1 or line[1].isspace()):
            continue

        parts = re.split(r"\s+", line)
        # Format A: z0 r0 g0 b0 z1 r1 g1 b1 (8 tokens)
        if len(parts) >= 8:
            try:
                z0 = float(parts[0])
                r0, g0, b0 = float(parts[1]), float(parts[2]), float(parts[3])
                z1 = float(parts[4])
                r1, g1, b1 = float(parts[5]), float(parts[6]), float(parts[7])
                raw_points.append((z0, r0, g0, b0))
                raw_points.append((z1, r1, g1, b1))
                continue
            except ValueError:
                pass

        # Format B: z0 r0/g0/b0 z1 r1/g1/b1 (4 tokens)
        if len(parts) >= 4:
            try:
                z0 = float(parts[0])
                rgb0 = _parse_rgb_token([parts[1]])
                z1 = float(parts[2])
                rgb1 = _parse_rgb_token([parts[3]])
                if rgb0 and rgb1:
                    raw_points.append((z0, *rgb0))
                    raw_points.append((z1, *rgb1))
                    continue
            except ValueError:
                pass

    if len(raw_points) < 2:
        raise ValueError("No valid color stops found in CPT file.")

    # Deduplicate consecutive identical points while preserving sharp step transitions
    z_vals = [p[0] for p in raw_points]
    zmin, zmax = min(z_vals), max(z_vals)
    span = (zmax - zmin) if zmax > zmin else 1.0

    # If RGB values are in 0..1 scale, upscale to 0..255
    max_c = max(max(p[1], p[2], p[3]) for p in raw_points)
    scale = 255.0 if max_c <= 1.0 else 1.0

    stops: list[list[float]] = []
    for z, r, g, b in sorted(raw_points, key=lambda x: x[0]):
        t = max(0.0, min(1.0, (z - zmin) / span))
        entry = [round(t, 6), round(r * scale, 2), round(g * scale, 2), round(b * scale, 2)]
        if not stops or stops[-1] != entry:
            stops.append(entry)

    return {
        "name": name,
        "stops": stops,
        "vmin": zmin,
        "vmax": zmax,
    }
