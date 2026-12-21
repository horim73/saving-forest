"""Trail network: SVG layout curves -> organic, connected, world-space polylines."""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

from .cabin_spec import CabinSpec
from .config import Grid, svg_to_world
from .geometry import (
    arc_length,
    cubic_bezier,
    nearest_point_on_polyline,
    parse_svg_path,
    polyline_intersections,
    rect_sdf,
    resample_polyline,
    sample_quadratic_segments,
    tangents_normals,
)
from .noise import noise1d
from .zones import Zones, clearing_norm

RANK = {"main": 0, "loop": 1, "yard": 2}


@dataclass
class Trail:
    name: str
    label: str
    cls: str
    width: float
    pts: np.ndarray
    start: dict = field(default_factory=lambda: {"type": "free"})
    end: dict = field(default_factory=lambda: {"type": "free"})
    z: np.ndarray | None = None
    crossings: list = field(default_factory=list)

    @property
    def rank(self) -> int:
        return RANK[self.cls]

    @property
    def s(self) -> np.ndarray:
        return arc_length(self.pts)

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def as_dict(self) -> dict:
        d = {
            "name": self.name,
            "label": self.label,
            "class": self.cls,
            "width_m": self.width,
            "length_m": round(self.length, 3),
            "start": self.start,
            "end": self.end,
            "crossings": self.crossings,
            "points": self.pts.round(4).tolist(),
        }
        if self.z is not None:
            d["profile_z"] = np.asarray(self.z).round(4).tolist()
        return d


def _stable_seed(seed: int, name: str) -> int:
    return seed * 1000 + zlib.crc32(name.encode()) % 997


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [a, b] (inclusive) of consecutive True values."""
    runs, start = [], None
    for k, v in enumerate(mask):
        if v and start is None:
            start = k
        elif not v and start is not None:
            runs.append((start, k - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _direction_name(p: np.ndarray) -> str:
    if abs(p[0]) >= abs(p[1]):
        return "east" if p[0] > 0 else "west"
    return "north" if p[1] > 0 else "south"


def _end_dir(pts: np.ndarray, which: str) -> np.ndarray:
    d = pts[-1] - pts[-3] if which == "end" else pts[0] - pts[2]
    return d / max(np.linalg.norm(d), 1e-12)


def _extend_to_boundary(pts: np.ndarray, which: str, half: float, spacing: float) -> tuple[np.ndarray, list]:
    p = pts[-1] if which == "end" else pts[0]
    tdir = _end_dir(pts, which)
    # outward normal of the nearest boundary
    if abs(p[0]) >= abs(p[1]):
        nrm = np.array([np.sign(p[0]), 0.0])
    else:
        nrm = np.array([0.0, np.sign(p[1])])
    d = tdir if tdir @ nrm > 0.5 else (tdir + 2 * nrm) / np.linalg.norm(tdir + 2 * nrm)
    with np.errstate(divide="ignore"):
        ts = [(np.sign(d[k]) * half - p[k]) / d[k] for k in range(2) if abs(d[k]) > 1e-9]
    t = min(v for v in ts if v > 0)
    q = p + d * t
    q = np.clip(q, -half, half)
    ext = np.linspace(p, q, max(2, int(np.ceil(t / spacing)) + 1))[1:]
    new = np.vstack([pts, ext]) if which == "end" else np.vstack([ext[::-1], pts])
    return new, [float(q[0]), float(q[1])]


def _push_out(pts: np.ndarray, rects, clearance: float, iters: int = 60) -> np.ndarray:
    """Move interior polyline points away from building footprints, then smooth."""
    pts = pts.copy()
    eps = 1e-3

    def sdf(P):
        return np.min([rect_sdf(P[:, 0], P[:, 1], r.xmin, r.xmax, r.ymin, r.ymax) for r in rects], axis=0)

    for _ in range(iters):
        d = sdf(pts)
        bad = d < clearance
        bad[0] = bad[-1] = False
        if not bad.any():
            break
        gx = (sdf(pts + [eps, 0]) - sdf(pts - [eps, 0])) / (2 * eps)
        gy = (sdf(pts + [0, eps]) - sdf(pts - [0, eps])) / (2 * eps)
        g = np.stack([gx, gy], 1)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        pts[bad] += g[bad] * (clearance - d[bad])[:, None] * 1.05
        sm = pts.copy()
        sm[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
        pts = sm
    return pts


def build_trails(cfg: dict, grid: Grid, zones: Zones, cabin: CabinSpec) -> tuple[list[Trail], dict]:
    tc = cfg["trails"]
    seed = int(cfg["world"]["seed"])
    spacing = float(tc["sample_spacing_m"])
    half = grid.half

    # 1) SVG -> world, resample, organic wobble
    pieces: list[Trail] = []
    for p in tc["paths"]:
        px = sample_quadratic_segments(parse_svg_path(p["svg_d"]))
        w = resample_polyline(svg_to_world(px, cfg), spacing)
        s = arc_length(w)
        _, nrm = tangents_normals(w)
        off = tc["wobble_amplitude_m"] * noise1d(s / tc["wobble_wavelength_m"], _stable_seed(seed, p["name"]))
        w = resample_polyline(w + nrm * off[:, None], spacing)
        w = np.clip(w, -half, half)

        # 2) cut where the trail enters the home clearing
        inside = clearing_norm(w[:, 0], w[:, 1], zones.clearing) < 1.0
        runs = [r for r in _runs(~inside) if (r[1] - r[0]) * spacing >= 3.0]
        for a, b in runs:
            seg = w[a : b + 1]
            start = {"type": "clearing"} if a > 0 else {"type": "free"}
            end = {"type": "clearing"} if b < len(w) - 1 else {"type": "free"}
            pieces.append(Trail(p["name"], p["label"], p["class"], float(p["width_m"]), seg, start, end))
        if len(runs) > 1:
            for t in pieces[-len(runs) :]:
                far = t.pts[np.argmax(np.linalg.norm(t.pts - np.array(zones.clearing["center"]), axis=1))]
                t.name = f"{p['name']}_{_direction_name(far)}"
                t.label = f"{p['label']} ({_direction_name(far)})"

    # 3) extend free ends near the boundary out of the world
    exits = []
    for t in pieces:
        for which in ("start", "end"):
            info = getattr(t, which)
            p = t.pts[0] if which == "start" else t.pts[-1]
            if info["type"] == "free" and max(abs(p[0]), abs(p[1])) > half - tc["exit_extend_m"]:
                t.pts, q = _extend_to_boundary(t.pts, which, half, spacing)
                setattr(t, which, {"type": "exit", "point": q})
                exits.append({"trail": t.name, "point": q})

    # 4) snap remaining free ends to the nearest other trail (junctions / connectors)
    pieces.sort(key=lambda t: (t.rank, t.name))
    junctions = []
    for t in pieces:
        for which in ("start", "end"):
            info = getattr(t, which)
            if info["type"] != "free":
                continue
            p = t.pts[0] if which == "start" else t.pts[-1]
            best = None
            for o in pieces:
                if o is t:
                    continue
                d, k, tt, c = nearest_point_on_polyline(o.pts, p)
                if best is None or d < best[0]:
                    best = (d, o, k, tt, c)
            if best is None or best[0] > tc["junction_snap_m"]:
                continue
            d, o, k, tt, c = best
            if d > 0.6:
                tdir = _end_dir(t.pts, which)
                conn = cubic_bezier(p, p + tdir * d * 0.45, c + (p - c) * 0.25, c, 48)
                conn = resample_polyline(conn, spacing)[1:]
                t.pts = np.vstack([t.pts, conn]) if which == "end" else np.vstack([conn[::-1], t.pts])
            s_par = o.s
            parent_s = float(s_par[k] + tt * (s_par[k + 1] - s_par[k]))
            setattr(t, which, {"type": "junction", "parent": o.name, "parent_s": round(parent_s, 4), "point": [float(c[0]), float(c[1])]})
            junctions.append({"child": t.name, "child_end": which, "parent": o.name, "parent_s": round(parent_s, 4), "point": [float(c[0]), float(c[1])]})

    for t in pieces:
        t.pts = resample_polyline(t.pts, spacing)

    # 5) yard paths inside the clearing: trail ends -> porch front / ramp front, plus a yard link
    rects = cabin.footprints
    porch = np.array(cabin.porch_front)
    rampf = np.array(cabin.ramp_front)
    yards: list[Trail] = []
    yw = float(tc["yard_width_m"])
    clearance = yw / 2 + 0.9
    for t in pieces:
        for which in ("start", "end"):
            if getattr(t, which)["type"] != "clearing":
                continue
            p0 = t.pts[0] if which == "start" else t.pts[-1]
            into = _end_dir(t.pts, which)  # continues the trail direction into the clearing
            to_ramp = p0[0] > 2.0 or p0[1] > 4.0
            p1, arrive, tname = (rampf, np.array([-1.0, 0.0]), "ramp_front") if to_ramp else (porch, np.array([0.0, 1.0]), "porch_front")
            L = np.linalg.norm(p1 - p0)
            curve = cubic_bezier(p0, p0 + into * L / 3, p1 - arrive * L / 3, p1, 96)
            curve = resample_polyline(_push_out(curve, rects, clearance), spacing)
            name = f"Y_{t.name}"
            yards.append(
                Trail(
                    name,
                    f"Yard path from {t.name}",
                    "yard",
                    yw,
                    curve,
                    {"type": "junction", "parent": t.name, "parent_s": round(0.0 if which == "start" else t.length, 4), "point": [float(p0[0]), float(p0[1])]},
                    {"type": "target", "target": tname, "point": [float(p1[0]), float(p1[1])]},
                )
            )
            junctions.append({"child": name, "child_end": "start", "parent": t.name, "parent_s": round(0.0 if which == "start" else t.length, 4), "point": [float(p0[0]), float(p0[1])]})
    L = np.linalg.norm(rampf - porch)
    link = cubic_bezier(porch, porch + np.array([1.0, 0.0]) * L / 3, rampf - np.array([0.0, 1.0]) * L / 3, rampf, 96)
    link = resample_polyline(_push_out(link, rects, clearance), spacing)
    yards.append(
        Trail(
            "Y_link",
            "Yard link porch <-> utility ramp",
            "yard",
            yw,
            link,
            {"type": "target", "target": "porch_front", "point": [float(porch[0]), float(porch[1])]},
            {"type": "target", "target": "ramp_front", "point": [float(rampf[0]), float(rampf[1])]},
        )
    )

    trails = sorted(pieces, key=lambda t: (t.rank, t.name)) + yards

    # 6) mid-trail crossings: the later trail is height-pinned to the earlier one at the crossing
    crossings = []
    for bi, b in enumerate(trails):
        sb = b.s
        for a in trails[:bi]:
            sa = a.s
            for i, tt, j, uu in polyline_intersections(b.pts, a.pts):
                s_b = sb[i] + tt * (sb[i + 1] - sb[i])
                s_a = sa[j] + uu * (sa[j + 1] - sa[j])
                if min(s_b, b.length - s_b, s_a, a.length - s_a) < 1.0:
                    continue  # an end-point junction, already handled
                pt = b.pts[i] + tt * (b.pts[i + 1] - b.pts[i])
                rec = {"trail": b.name, "trail_s": round(float(s_b), 4), "other": a.name, "other_s": round(float(s_a), 4), "point": [float(pt[0]), float(pt[1])]}
                b.crossings.append(rec)
                crossings.append(rec)

    network = {
        "exits": exits,
        "junctions": junctions,
        "crossings": crossings,
        "targets": {"porch_front": list(cabin.porch_front), "ramp_front": list(cabin.ramp_front), "dock": list(cabin.dock)},
    }
    return trails, network


def trail_graph_connected(trails: list[Trail]) -> tuple[bool, list[list[str]]]:
    """Union-find over trails (junctions) + a 'home' node (yard targets)."""
    parent = {t.name: t.name for t in trails}
    parent["home"] = "home"

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for t in trails:
        for info in (t.start, t.end):
            if info["type"] == "junction":
                union(t.name, info["parent"])
            elif info["type"] == "target":
                union(t.name, "home")
        for c in t.crossings:
            union(t.name, c["other"])
    groups: dict[str, list[str]] = {}
    for k in parent:
        groups.setdefault(find(k), []).append(k)
    comps = sorted(sorted(g) for g in groups.values())
    return len(comps) == 1, comps
