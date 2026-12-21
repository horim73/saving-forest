"""Cabin / home-base footprint derived from config (shared by terrain, routes, Blender, MuJoCo)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Rect:
    name: str
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    def as_dict(self) -> dict:
        return {"name": self.name, "xmin": self.xmin, "xmax": self.xmax, "ymin": self.ymin, "ymax": self.ymax}


@dataclass(frozen=True)
class CabinSpec:
    main: Rect
    porch: Rect
    steps: Rect
    annex: Rect
    ramp: Rect
    pad: Rect
    pad_corner_radius: float
    floor_height: float
    ramp_angle_deg: float
    porch_front: tuple[float, float]
    ramp_front: tuple[float, float]
    dock: tuple[float, float]
    door_clear_width: float
    footprints: tuple[Rect, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict:
        return {
            "main": self.main.as_dict(),
            "porch": self.porch.as_dict(),
            "steps": self.steps.as_dict(),
            "annex": self.annex.as_dict(),
            "ramp": self.ramp.as_dict(),
            "pad": self.pad.as_dict(),
            "pad_corner_radius_m": self.pad_corner_radius,
            "floor_height_m": self.floor_height,
            "ramp_angle_deg": self.ramp_angle_deg,
            "porch_front": list(self.porch_front),
            "ramp_front": list(self.ramp_front),
            "dock": list(self.dock),
            "door_clear_width_m": self.door_clear_width,
        }


def build_cabin_spec(cfg: dict) -> CabinSpec:
    c = cfg["cabin"]
    mx, my = c["main_size_m"]
    main = Rect("main", -mx / 2, mx / 2, -my / 2, my / 2)
    porch = Rect("porch", main.xmin, main.xmax, main.ymin - c["porch_depth_m"], main.ymin)
    steps = Rect("steps", -1.0, 1.0, porch.ymin - c["steps_depth_m"], porch.ymin)
    ax, ay = c["annex_size_m"]
    annex = Rect("annex", main.xmax, main.xmax + ax, -ay / 2, ay / 2)
    run = c["floor_height_m"] / math.tan(math.radians(c["ramp_max_deg"]))
    rw = c["ramp_width_m"]
    ramp = Rect("ramp", annex.xmax, annex.xmax + run, -rw / 2, rw / 2)
    m = c["pad_margin_m"]
    pad = Rect(
        "pad",
        min(main.xmin, porch.xmin, steps.xmin) - m,
        max(annex.xmax, ramp.xmax) + m,
        steps.ymin - m,
        max(main.ymax, annex.ymax) + m,
    )
    porch_front = (0.0, steps.ymin - 0.8)
    ramp_front = (ramp.xmax + 0.8, 0.0)
    dock = (ramp.xmax + c["dock_offset_m"], 0.0)
    return CabinSpec(
        main=main,
        porch=porch,
        steps=steps,
        annex=annex,
        ramp=ramp,
        pad=pad,
        pad_corner_radius=c["pad_corner_radius_m"],
        floor_height=c["floor_height_m"],
        ramp_angle_deg=math.degrees(math.atan(c["floor_height_m"] / run)),
        porch_front=porch_front,
        ramp_front=ramp_front,
        dock=dock,
        door_clear_width=c["door_clear_width_m"],
        footprints=(main, porch, steps, annex, ramp),
    )
