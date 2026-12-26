import math


def bbox_percent(top, bottom, left, right) -> float:
    """Calculate the spherical fraction of Earth's surface area covered by a bounding box."""
    lat1, lat2 = sorted(
        (
            math.radians(max(-90.0, min(90.0, float(bottom)))),
            math.radians(max(-90.0, min(90.0, float(top)))),
        )
    )
    left_f = float(left)
    right_f = float(right)
    if right_f >= left_f:
        dlon = math.radians(min(360.0, right_f - left_f))
    else:
        dlon = math.radians(min(360.0, (360.0 - left_f) + right_f))
    return (dlon * (math.sin(lat2) - math.sin(lat1))) / (4.0 * math.pi)
