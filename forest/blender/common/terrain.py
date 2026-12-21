"""Terrain mesh construction and semantic attribute baking for Saving Forest.

Builds the terrain mesh from the layout heightfield, bakes all semantic node
attributes that drive material blending and vegetation scattering, and returns
the Blender object for further processing by materials.py and build_world.py.

All attribute names begin with 'sf_' to avoid collisions.

Attributes on mesh POINT domain (per vertex):
    sf_zone_color         FLOAT_COLOR  — visual zone tint (kept from layout)
    sf_trail_edge_dist    FLOAT        — signed distance to nearest trail edge, m
                                         (<0 = on trail, >0 = off trail)
    sf_clearing_norm      FLOAT        — clearing ellipse normalised distance (1 on rim, <1 inside)
    sf_pad_sdf            FLOAT        — cabin pad SDF (< 0 inside flat pad)
    sf_moisture           FLOAT [0–1]  — moisture proxy: high in swale, clearing, low areas
    sf_slope_deg          FLOAT        — slope in degrees (0.2 m grid gradient)
    sf_canopy_cover       FLOAT [0–1]  — procedural canopy-shadow proxy (high under hill conifers)
    sf_north              FLOAT [0–1]  — north-facing slope factor
    UV map "UVMap"        world XY in meters (base-scene; textures scaled by 1 / physical size)

    sf_zone_color is a DEBUG visualisation only; the base scene beauty material does not use it.

The moisture and canopy_cover attributes are procedural (noise-driven) so they
are present even before any trees are scattered; they will be refined in placement.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from forest.worldgen.noise import fbm  # noqa: E402

LAYOUT = REPO / "forest" / "exports" / "layout"


def _load_mask(name: str) -> np.ndarray:
    return np.load(LAYOUT / "masks" / name)


# ---------------------------------------------------------------------------
# build mesh
# ---------------------------------------------------------------------------


def build_terrain_mesh(H: np.ndarray, meta: dict) -> tuple[bpy.types.Object, np.ndarray]:
    """Build the terrain mesh (same SW→NE triangulation as layout).

    Returns (object, triangle_vertex_indices) so callers can verify topology.
    If a mesh named 'Terrain_Visual' already exists it is replaced.
    """
    # Remove old object if present (re-build on every run to pick up mask updates)
    old = bpy.data.objects.get("Terrain_Visual")
    if old is not None:
        bpy.data.meshes.remove(old.data, do_unlink=True)

    n = H.shape[0]
    dx = meta["grid_spacing_m"]
    half = meta["half_extent_m"]
    xs = -half + np.arange(n) * dx
    X, Y = np.meshgrid(xs, xs)
    co = np.stack([X, Y, H.astype(np.float64)], axis=-1).reshape(-1, 3).astype(np.float32)

    v = np.arange(n * n, dtype=np.int64).reshape(n, n)
    sw, se, ne, nw = v[:-1, :-1], v[:-1, 1:], v[1:, 1:], v[1:, :-1]
    t0 = np.stack([sw, se, ne], axis=-1)   # SW-SE-NE
    t1 = np.stack([sw, ne, nw], axis=-1)   # SW-NE-NW  (MuJoCo split)
    tris = np.stack([t0, t1], axis=2).reshape(-1, 3).astype(np.int32)
    nf = tris.shape[0]

    mesh = bpy.data.meshes.new("Terrain_Visual")
    mesh.vertices.add(n * n)
    mesh.vertices.foreach_set("co", co.ravel())
    mesh.loops.add(nf * 3)
    mesh.loops.foreach_set("vertex_index", tris.ravel())
    mesh.polygons.add(nf)
    mesh.polygons.foreach_set("loop_start", np.arange(0, nf * 3, 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    try:
        mesh.shade_smooth()
    except AttributeError:
        mesh.polygons.foreach_set("use_smooth", np.ones(nf, dtype=bool))

    add_world_uv(mesh, co[:, :2])

    obj = bpy.data.objects.new("Terrain_Visual", mesh)
    obj["sf_id"] = "terrain"
    obj["sf_class"] = "terrain"
    obj["sf_semantic_id"] = 1
    obj["sf_heightfield_sha16"] = meta["heightfield_sha16"]
    obj["sf_physics"] = json.dumps({
        "type": "hfield",
        "file": "physics/exports/terrain_hfield.bin",
        "size": [meta["half_extent_m"], meta["half_extent_m"], meta["elevation_range_m"], 1.0],
        "pos": [0, 0, 0],
    })
    return obj, tris


def add_world_uv(mesh, xy: np.ndarray, name: str = "UVMap") -> None:
    """UV = world XY in meters, so materials scale textures by 1 / physical tile size and
    tangent-space normal maps get valid tangents (+X, +Y). Visual only; geometry is unchanged."""
    uv = mesh.uv_layers.get(name) or mesh.uv_layers.new(name=name)
    vidx = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", vidx)
    uv.data.foreach_set("uv", np.ascontiguousarray(xy[vidx], dtype=np.float32).ravel())


# ---------------------------------------------------------------------------
# semantic attributes
# ---------------------------------------------------------------------------


def _swale_distance(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, float]:
    """Distance to the configured drainage swale polyline (world.toml [terrain.swale])."""
    from forest.worldgen.config import load_config, norm_to_world
    from forest.worldgen.geometry import resample_polyline

    cfg = load_config()
    sw = cfg["terrain"]["swale"]
    pts = resample_polyline(norm_to_world(np.array(sw["points"]), cfg), 0.5)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    best = np.full(len(P), np.inf)
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        best = np.minimum(best, np.linalg.norm(P - (a + t[:, None] * ab), axis=1))
    return best.reshape(X.shape), float(sw["half_width_m"])


def noise_moisture(X: np.ndarray, Y: np.ndarray, seed: int) -> np.ndarray:
    """World-locked moisture patches (shared by terrain and backdrop so the seam is continuous)."""
    n = fbm(X / 16.0, Y / 16.0, seed=seed + 7, octaves=4, gain=0.55)
    return np.clip(0.5 + 0.55 * n, 0.0, 1.0)


def _moisture_field(H: np.ndarray, dx: float, seed: int) -> np.ndarray:
    """base scene moisture proxy in [0, 1]: swale + topographic hollows + low ground + noise patches."""
    from forest.worldgen.geometry import gaussian_blur

    n = H.shape[0]
    half = (n - 1) * dx / 2.0
    xs = -half + np.arange(n) * dx
    X, Y = np.meshgrid(xs, xs)
    Hd = H.astype(np.float64)
    hollow = np.clip((gaussian_blur(Hd, 6.0 / dx) - Hd) / 0.35, 0.0, 1.0)
    low = 1.0 - (Hd - Hd.min()) / max(float(np.ptp(Hd)), 1e-6)
    dist, hw = _swale_distance(X, Y)
    swale = np.exp(-((dist / (0.7 * hw)) ** 2))
    m = 0.5 * swale + 0.35 * hollow + 0.2 * low + 0.45 * (noise_moisture(X, Y, seed) - 0.5)
    return np.clip(m, 0.0, 1.0).astype(np.float32)


def north_facing(H: np.ndarray, dx: float) -> np.ndarray:
    """1 on slopes facing north (shaded, mossier), 0 on flat / south-facing ground."""
    from forest.worldgen.geometry import gaussian_blur

    gy, _ = np.gradient(gaussian_blur(H.astype(np.float64), 1.0 / dx), dx)
    return np.clip(-gy / np.tan(np.radians(12.0)), 0.0, 1.0).astype(np.float32)


def _canopy_cover_field(H: np.ndarray, dx: float, clearing_norm: np.ndarray, seed: int) -> np.ndarray:
    """Canopy cover proxy: high under hills (conifers) and away from the clearing."""
    n = H.shape[0]
    half = n // 2
    xs = -half * dx + np.arange(n) * dx
    X, Y = np.meshgrid(xs, xs)

    # Coarse fBm pattern to break up the canopy in an organic way
    pat = fbm(X / 40.0, Y / 40.0, seed=seed + 13, octaves=3, gain=0.5)
    pat = (pat - pat.min()) / (pat.max() - pat.min() + 1e-9)

    # Clearing reduces canopy cover
    in_clearing = np.clip(1.0 - clearing_norm, 0.0, 1.0)
    cover = np.clip(0.6 * pat + 0.4 * (1.0 - in_clearing), 0.0, 1.0).astype(np.float32)
    return cover


def bake_semantic_attributes(obj: bpy.types.Object, H: np.ndarray, meta: dict, seed: int = 20261121) -> None:
    """Compute and store all sf_ vertex attributes on obj.data."""
    mesh = obj.data
    n = H.shape[0]
    dx = meta["grid_spacing_m"]

    # --- load pre-computed masks from layout export ---
    trail_edge_dist = _load_mask("node_trail_edge_dist.npy")
    clearing_norm = _load_mask("node_clearing_norm.npy")
    pad_sdf = _load_mask("node_pad_sdf.npy")
    challenge_norm = _load_mask("node_challenge_norm.npy")

    # --- slope (degrees) from heightfield gradient ---
    gy, gx = np.gradient(H.astype(np.float64), dx)
    slope = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)

    # --- procedural masks ---
    moisture = _moisture_field(H, dx, seed)
    canopy = _canopy_cover_field(H, dx, clearing_norm, seed)

    # --- zone colour (kept from layout, regenerated here for consistency) ---
    t = np.clip(slope / 18.0, 0, 1)[..., None]
    col = (1 - t) * np.array([0.045, 0.105, 0.030]) + t * np.array([0.190, 0.150, 0.045])
    chall = challenge_norm <= 1.0
    clearing = clearing_norm <= 1.0
    trail = trail_edge_dist <= 0.0
    pad = pad_sdf <= 0.0
    col = np.where(chall[..., None], col * 0.45 + np.array([0.32, 0.075, 0.03]) * 0.55, col)
    col = np.where(clearing[..., None], np.array([0.11, 0.17, 0.045]), col)
    col = np.where(trail[..., None], np.array([0.36, 0.28, 0.16]), col)
    col = np.where(pad[..., None], np.array([0.30, 0.235, 0.14]), col)
    rgba = np.concatenate([col, np.ones(col.shape[:2] + (1,))], axis=-1).reshape(-1, 4).astype(np.float32)

    def _set_float_color(name: str, data: np.ndarray) -> None:
        attr = mesh.color_attributes.get(name) or mesh.color_attributes.new(name, "FLOAT_COLOR", "POINT")
        attr.data.foreach_set("color", data.ravel())

    def _set_float(name: str, data: np.ndarray) -> None:
        attr = mesh.attributes.get(name) or mesh.attributes.new(name, "FLOAT", "POINT")
        attr.data.foreach_set("value", data.astype(np.float32).ravel())

    _set_float_color("sf_zone_color", rgba)
    _set_float("sf_trail_edge_dist", trail_edge_dist)
    _set_float("sf_clearing_norm", clearing_norm)
    _set_float("sf_pad_sdf", pad_sdf)
    _set_float("sf_slope_deg", slope)
    _set_float("sf_moisture", moisture)
    _set_float("sf_canopy_cover", canopy)
    _set_float("sf_north", north_facing(H, dx))

    mesh.update()


# ---------------------------------------------------------------------------
# BVH measurement (re-exposed for validation scripts)
# ---------------------------------------------------------------------------


def measure_vertex_z(obj: bpy.types.Object) -> np.ndarray:
    """Read vertex z-coordinates from the evaluated mesh.  Reshape to (n, n)."""
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    nv = len(me.vertices)
    co = np.zeros(nv * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    n = int(round(nv ** 0.5))
    return co.reshape(-1, 3)[:, 2].reshape(n, n)
