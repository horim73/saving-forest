"""Named zones: home clearing, glades, challenge slopes, litter zones."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import norm_to_world, svg_to_world
from .geometry import ellipse_angle, ellipse_norm

# Cell zone labels (priority order when overlapping: pad > trail > clearing > challenge > general)
ZONE_GENERAL = 0
ZONE_CHALLENGE = 1
ZONE_CLEARING = 2
ZONE_TRAIL = 3
ZONE_PAD = 4
ZONE_NAMES = {
    ZONE_GENERAL: "general",
    ZONE_CHALLENGE: "challenge",
    ZONE_CLEARING: "clearing",
    ZONE_TRAIL: "trail",
    ZONE_PAD: "cabin_pad",
}


@dataclass
class Zones:
    clearing: dict
    glades: list[dict]
    challenge: list[dict]
    litter: list[dict]

    def as_dict(self) -> dict:
        c = dict(self.clearing)
        return {
            "home_clearing": c,
            "glades": self.glades,
            "challenge": self.challenge,
            "litter": self.litter,
        }


def build_zones(cfg: dict) -> Zones:
    seed = int(cfg["world"]["seed"])
    zc = cfg["zones"]["home_clearing"]
    rng = np.random.default_rng(seed + 501)
    harmonics = []
    for k in range(2, 6):
        harmonics.append({"k": k, "amp": float(rng.uniform(0.3, 1.0) / k), "phase": float(rng.uniform(0, 2 * np.pi))})
    total = sum(h["amp"] for h in harmonics)
    for h in harmonics:
        h["amp"] = h["amp"] / total
    center = norm_to_world(zc["center"], cfg)
    clearing = {
        "name": "home_clearing",
        "center": [float(center[0]), float(center[1])],
        "radius_m": [float(r) for r in zc["radius_m"]],
        "rotation_deg": float(zc["rotation_deg"]),
        "edge_noise": float(zc["edge_noise"]),
        "harmonics": harmonics,
        "blend_m": float(zc["blend_m"]),
    }
    glades = []
    for g in cfg["zones"].get("glades", []):
        c = norm_to_world(g["center"], cfg)
        glades.append({"name": g["name"], "center": [float(c[0]), float(c[1])], "radius_m": float(g["radius_m"])})
    challenge = []
    for z in cfg["zones"].get("challenge", []):
        c = norm_to_world(z["center"], cfg)
        challenge.append(
            {
                "name": z["name"],
                "center": [float(c[0]), float(c[1])],
                "radius_m": [float(r) for r in z["radius_m"]],
                "rotation_deg": float(z.get("rotation_deg", 0.0)),
            }
        )
    lz = cfg["zones"]["litter"]
    pts = svg_to_world(np.array(lz["svg_px"], dtype=np.float64), cfg)
    litter = [
        {"name": f"litter_zone_{k + 1:02d}", "center": [float(p[0]), float(p[1])], "radius_m": float(lz["radius_m"])}
        for k, p in enumerate(pts)
    ]
    return Zones(clearing=clearing, glades=glades, challenge=challenge, litter=litter)


def clearing_norm(X, Y, clearing: dict, grow_m: float = 0.0) -> np.ndarray:
    """Normalised distance to the organic clearing edge (1.0 on the edge)."""
    cx, cy = clearing["center"]
    rx, ry = clearing["radius_m"]
    rot = clearing["rotation_deg"]
    d = ellipse_norm(X, Y, cx, cy, rx + grow_m, ry + grow_m, rot)
    th = ellipse_angle(X, Y, cx, cy, rot)
    wob = np.zeros_like(d)
    for h in clearing["harmonics"]:
        wob += h["amp"] * np.sin(h["k"] * th + h["phase"])
    return d / (1.0 + clearing["edge_noise"] * wob)


def clearing_edge_polygon(clearing: dict, n: int = 256) -> np.ndarray:
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)  # geometric angle in the ellipse frame
    r = np.ones_like(th)
    for h in clearing["harmonics"]:
        r += clearing["edge_noise"] * h["amp"] * np.sin(h["k"] * th + h["phase"])
    rx, ry = clearing["radius_m"]
    q = np.sqrt((np.cos(th) / rx) ** 2 + (np.sin(th) / ry) ** 2)
    t = r / q
    u = t * np.cos(th)
    v = t * np.sin(th)
    a = np.radians(clearing["rotation_deg"])
    c, s = np.cos(a), np.sin(a)
    x = clearing["center"][0] + c * u - s * v
    y = clearing["center"][1] + s * u + c * v
    return np.stack([x, y], axis=1)


def challenge_norm(X, Y, challenge: list[dict], grow_m: float = 0.0) -> np.ndarray:
    """Minimum normalised distance to any challenge zone (inf if there are none)."""
    out = np.full(np.shape(X), np.inf)
    for z in challenge:
        rx, ry = z["radius_m"]
        d = ellipse_norm(X, Y, z["center"][0], z["center"][1], max(rx + grow_m, 0.1), max(ry + grow_m, 0.1), z["rotation_deg"])
        out = np.minimum(out, d)
    return out
