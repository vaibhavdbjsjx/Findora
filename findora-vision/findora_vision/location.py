"""Turn pixel boxes into a human description of *where* an item is.

Priority:
  1. Named zones you defined for this camera ("key hook", "shoe rack", "TV unit")
     — python -m findora_vision zones
  2. Furniture found by the detector in the same frame ("on the table")
  3. Position in the camera view ("bottom left of the view")
"""

from __future__ import annotations

from typing import Sequence

from .contracts import LocationInfo
from .detector import Detection
from .geometry import area, center, contains_point, diag, intersection, point_box_distance, region_name

CONTAINERS = {"cabinet"}  # things you put items *in*


def zone_boxes(zones, width: int, height: int) -> list[tuple[str, list[float], str]]:
    """Config zones (fractions of the frame) -> (name, pixel box, relation)."""
    out = []
    for z in zones or []:
        x1, y1, x2, y2 = z.box
        out.append((z.name, [x1 * width, y1 * height, x2 * width, y2 * height], z.relation))
    return out


def describe_location(box: Sequence[float], anchors: list[Detection], width: int, height: int, zones=None) -> LocationInfo:
    region = region_name(box, width, height)
    cx, cy = center(box)
    bottom = (cx, box[3] - 0.05 * (box[3] - box[1]))  # point the object rests on
    obj_area = max(area(box), 1.0)

    # 1. named zones (the most specific thing the user told us)
    best_zone, best_zone_area = None, float("inf")
    for name, zb, relation in zone_boxes(zones, width, height):
        if contains_point(zb, cx, cy) or contains_point(zb, *bottom) or intersection(box, zb) / obj_area >= 0.5:
            if area(zb) < best_zone_area:
                best_zone, best_zone_area = (name, relation), area(zb)
    if best_zone is not None:
        name, relation = best_zone
        return LocationInfo(anchor=name.lower(), relation=relation, region=region, description=f"{relation} the {name.lower()}")

    # 2. furniture
    best, best_area, relation = None, float("inf"), None
    for a in anchors:
        overlap = intersection(box, a.box) / obj_area
        if contains_point(a.box, *bottom) or overlap >= 0.5:
            a_area = area(a.box)
            if a_area < best_area:  # the most specific (smallest) supporting anchor wins
                best, best_area = a, a_area
                relation = "in" if a.label in CONTAINERS and overlap >= 0.9 else "on"
    if best is None:
        limit = 0.12 * diag(width, height)
        nearest, nearest_d = None, float("inf")
        for a in anchors:
            d = point_box_distance(cx, cy, a.box)
            if d < nearest_d:
                nearest, nearest_d = a, d
        if nearest is not None and nearest_d <= limit:
            best, relation = nearest, "near"

    if best is not None:
        name = best.display or best.label
        return LocationInfo(anchor=best.label, relation=relation, region=region, description=f"{relation} the {name}")
    # 3. position in the view
    return LocationInfo(anchor=None, relation=None, region=region, description=f"{region} of the view")
