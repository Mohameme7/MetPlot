import matplotlib.colors as mcolors
import io


def read_file(file):
    with open(file, "r", encoding="utf-8") as fh:
        return fh.read()


def parse_cpt_string(cpt_string):
    """Parse CPT text into normalized [(pos, (r, g, b)), ...] stops."""
    cpt_colors = []
    cpt_file = io.StringIO(cpt_string)

    for line in cpt_file:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped[0] in ("B", "F", "N"):
            continue
        parts = stripped.split()
        if len(parts) == 8:
            pos1, r1, g1, b1, pos2, r2, g2, b2 = map(float, parts)
            cpt_colors.append((pos1 / 100, (r1 / 255, g1 / 255, b1 / 255)))
            cpt_colors.append((pos2 / 100, (r2 / 255, g2 / 255, b2 / 255)))

    cpt_colors = sorted(set(cpt_colors), key=lambda x: x[0])

    if cpt_colors:
        first_pos = cpt_colors[0][0]
        last_pos = cpt_colors[-1][0]
        span = last_pos - first_pos
        if abs(span) < 1e-12:
            if len(cpt_colors) == 1:
                return [(0.0, cpt_colors[0][1]), (1.0, cpt_colors[0][1])]
            denom = max(1, len(cpt_colors) - 1)
            return [(idx / denom, color) for idx, (_, color) in enumerate(cpt_colors)]

        normalized_colors = [
            ((pos - first_pos) / span, color) for pos, color in cpt_colors
        ]
        return normalized_colors

    return []


def create_colormap(cpt_colors):
    """Creates a colormap for matplotlib from parsed CPT colors"""
    positions = [c[0] for c in cpt_colors]
    rgb_colors = [c[1] for c in cpt_colors]
    cmap = mcolors.LinearSegmentedColormap.from_list('custom_cmap', list(zip(positions, rgb_colors)))
    return cmap


