"""Plate <-> vehicle association.

Joint YOLO emits both classes in one inference (no extra cost). A plate
belongs to a vehicle if its centre falls inside the vehicle box and the
plate is much smaller. One vehicle may own 0..n plates (trailers, stacked
parking); each plate links to exactly one vehicle (best containment).
"""
from __future__ import annotations


def contains(vehicle_box, plate_box, margin: float = 8.0) -> bool:
    """Plate centre inside vehicle box (margin tolerates box jitter)."""
    cx = (plate_box.x1 + plate_box.x2) / 2
    cy = (plate_box.y1 + plate_box.y2) / 2
    return (vehicle_box.x1 - margin <= cx <= vehicle_box.x2 + margin and
            vehicle_box.y1 - margin <= cy <= vehicle_box.y2 + margin and
            plate_box.w * plate_box.h < vehicle_box.w * vehicle_box.h)


def link(plate_tracks, vehicle_tracks):
    """Returns {plate_id: vehicle_track}. Sets v.plate_ids for reverse lookup."""
    for v in vehicle_tracks:
        v.plate_ids = getattr(v, "plate_ids", set())
    out = {}
    for p in plate_tracks:
        best, best_area = None, float("inf")
        for v in vehicle_tracks:
            if contains(v.box, p.box):
                area = v.box.w * v.box.h
                if area < best_area:  # tightest enclosing vehicle wins
                    best, best_area = v, area
        if best is not None:
            out[p.id] = best
            best.plate_ids.add(p.id)
            p.vehicle_id = best.id
    return out
