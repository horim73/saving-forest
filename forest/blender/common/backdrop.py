"""Diorama soil skirt (65_Diorama) and backdrop ring (60_Backdrop).

Both share the terrain's exact boundary vertices (same float32 heights), so the seams are watertight.
Neither has physics: sf_physics = "none". The canonical terrain mesh is never modified.

Backdrop ring
    A square annulus from the world edge (50 m) to 270 m with ~13k vertices (rings of 2000 -> 125
    vertices). Heights continue the edge (edge height + outward edge slope, fading) into a world-locked
    fBm continuation that rises gently (+9 m at 270 m) so ground cameras never see the horizon line.
    Inner-ring normals are copied from the terrain's edge normals -> no shading seam. It carries the
    same sf_* attributes as the terrain (blended from the edge values) and uses the same material.
    Trails that exit the world continue ~30 m and fade.

Diorama skirt
    Four walls whose top edge is the exact terrain boundary profile, down to z = SKIRT_BOTTOM, plus a
    bottom cap. UV = (meters along the wall, z meters); sf_depth = meters below the terrain edge.
"""

from __future__ import annotations

import json
from pathlib import Path

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[3]
LAYOUT = REPO / "forest" / "exports" / "layout"
SKIRT_BOTTOM = -2.0
RING_OFFSETS = [  # (distance beyond the world edge in m, vertices per ring)
    (0.0, 2000), (0.2, 2000), (0.5, 2000), (1.0, 2000), (1.8, 2000),
    (3.0, 500), (5.0, 500), (7.5, 500),
    (11.0, 250), (16.0, 250),
    (23.0, 125), (33.0, 125), (46.0, 125), (65.0, 125), (90.0, 125), (125.0, 125), (170.0, 125), (220.0, 125),
]
BACKDROP_RISE_M = 9.0


def boundary_nodes(n: int) -> np.ndarray:
    """(i, j) of the 4(n-1) boundary nodes, counter-clockwise from the SW corner along the south edge."""
    k = np.arange(n - 1)
    south = np.stack([np.zeros_like(k), k], 1)
    east = np.stack([k, np.full_like(k, n - 1)], 1)
    north = np.stack([np.full_like(k, n - 1), n - 1 - k], 1)
    west = np.stack([n - 1 - k, np.zeros_like(k)], 1)
    return np.concatenate([south, east, north, west])


def square_points(frac: np.ndarray, r: float) -> np.ndarray:
    """Points on the square of half-size r at perimeter fraction frac (same CCW order)."""
    s = (frac % 1.0) * 8.0 * r
    side = np.minimum((s // (2 * r)).astype(int), 3)
    t = s - side * 2 * r
    x = np.select([side == 0, side == 1, side == 2], [-r + t, r, r - t], -r)
    y = np.select([side == 0, side == 1, side == 2], [-r, -r + t, r], r - t)
    return np.stack([x, y], 1)


def _edge_sample(vals: np.ndarray, frac: np.ndarray) -> np.ndarray:
    m = len(vals)
    f = (frac % 1.0) * m
    i0 = np.floor(f).astype(int) % m
    w = f - np.floor(f)
    return vals[i0] * (1 - w) + vals[(i0 + 1) % m] * w


# --------------------------------------------------------------------------- skirt


def build_diorama_skirt(H: np.ndarray, meta: dict, mat, col):
    old = bpy.data.objects.get("Diorama_Skirt")
    if old:
        bpy.data.meshes.remove(old.data, do_unlink=True)
    n = H.shape[0]
    half, dx = meta["half_extent_m"], meta["grid_spacing_m"]
    xs = -half + np.arange(n) * dx
    verts, faces, uvs_v, depth_v = [], [], [], []
    per = 0.0
    sides = [
        [(0, j) for j in range(n)],
        [(i, n - 1) for i in range(n)],
        [(n - 1, j) for j in range(n - 1, -1, -1)],
        [(i, 0) for i in range(n - 1, -1, -1)],
    ]
    for side in sides:
        base = len(verts)
        for k, (i, j) in enumerate(side):
            x, y, z = xs[j], xs[i], float(H[i, j])
            u = per + k * dx
            verts += [(x, y, SKIRT_BOTTOM), (x, y, z)]
            uvs_v += [(u, SKIRT_BOTTOM), (u, z)]
            depth_v += [z - SKIRT_BOTTOM, 0.0]
        for k in range(len(side) - 1):
            b0, t0, b1, t1 = base + 2 * k, base + 2 * k + 1, base + 2 * k + 2, base + 2 * k + 3
            faces.append((b0, b1, t1, t0))
        per += (len(side) - 1) * dx
    cap = len(verts)
    for x, y in ((-half, -half), (-half, half), (half, half), (half, -half)):  # faces down
        verts.append((x, y, SKIRT_BOTTOM))
        uvs_v.append((x, y))
        depth_v.append(0.0 - SKIRT_BOTTOM)
    faces.append((cap, cap + 1, cap + 2, cap + 3))

    mesh = bpy.data.meshes.new("Diorama_Skirt")
    mesh.from_pydata(verts, [], faces)
    uv = mesh.uv_layers.new(name="UVMap")
    vidx = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", vidx)
    uv.data.foreach_set("uv", np.asarray(uvs_v, dtype=np.float32)[vidx].ravel())
    a = mesh.attributes.new("sf_depth", "FLOAT", "POINT")
    a.data.foreach_set("value", np.asarray(depth_v, dtype=np.float32))
    mesh.update()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new("Diorama_Skirt", mesh)
    obj["sf_id"] = "diorama_skirt"
    obj["sf_class"] = "diorama"
    obj["sf_semantic_id"] = 91
    obj["sf_physics"] = "none"
    col.objects.link(obj)

    # seam check: skirt top vertices vs the terrain boundary heights
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)[:cap]
    tops = co[1::2]
    ii = np.clip(np.round((tops[:, 1] + half) / dx).astype(int), 0, n - 1)
    jj = np.clip(np.round((tops[:, 0] + half) / dx).astype(int), 0, n - 1)
    err = float(np.max(np.abs(tops[:, 2].astype(np.float64) - H[ii, jj].astype(np.float64))))
    return obj, {"top_vertices": int(len(tops)), "seam_max_abs_err_m": err, "bottom_z_m": SKIRT_BOTTOM}


# --------------------------------------------------------------------------- backdrop


def build_backdrop_ring(H: np.ndarray, meta: dict, terrain_obj, mat, col, seed: int):
    import sys

    sys.path.insert(0, str(REPO))
    from forest.worldgen.noise import fbm

    from .terrain import _moisture_field, add_world_uv, noise_moisture, north_facing

    old = bpy.data.objects.get("Backdrop_Ring")
    if old:
        bpy.data.meshes.remove(old.data, do_unlink=True)
    n = H.shape[0]
    half, dx = meta["half_extent_m"], meta["grid_spacing_m"]
    bn = boundary_nodes(n)
    m = len(bn)
    edge_h = H[bn[:, 0], bn[:, 1]].astype(np.float64)
    inner = np.clip(bn - np.sign(bn - (n - 1) / 2).astype(int), 0, n - 1)  # one node inward
    edge_slope = np.clip((edge_h - H[inner[:, 0], inner[:, 1]]) / dx, -0.25, 0.25)
    moist_t = _moisture_field(H, dx, seed)[bn[:, 0], bn[:, 1]]
    north_t = north_facing(H, dx)[bn[:, 0], bn[:, 1]]
    trail_t = np.load(LAYOUT / "masks" / "node_trail_edge_dist.npy")[bn[:, 0], bn[:, 1]]

    rings, verts, fracs, dists = [], [], [], []
    for d, cnt in RING_OFFSETS:
        f = np.arange(cnt) / cnt
        pts = square_points(f, half + d)
        if d == 0.0:
            assert cnt == m
            pts = np.stack([-half + bn[:, 1] * dx, -half + bn[:, 0] * dx], 1)
        rings.append((len(verts), cnt))
        verts.extend(pts.tolist())
        fracs.append(f)
        dists.append(np.full(cnt, d))
    xy = np.asarray(verts)
    frac = np.concatenate(fracs)
    dist = np.concatenate(dists)

    eh = _edge_sample(edge_h, frac)
    es = _edge_sample(edge_slope, frac)
    X, Y = xy[:, 0], xy[:, 1]
    cont = float(np.median(edge_h)) + 1.4 * fbm(X / 46.0, Y / 46.0, seed + 21, octaves=3, gain=0.45)
    w = np.clip(dist / 18.0, 0, 1)
    w = w * w * (3 - 2 * w)
    rise = BACKDROP_RISE_M * np.clip((dist - 40.0) / 180.0, 0, 1) ** 1.5
    z = (eh + es * dist * np.exp(-dist / 6.0)) * (1 - w) + cont * w + rise
    z[: m] = edge_h  # exact seam (float32 terrain heights)

    faces = []
    for (a0, na), (b0, nb) in zip(rings[:-1], rings[1:]):
        ratio = na // nb
        for j in range(nb):
            for k in range(ratio):
                i = j * ratio + k
                faces.append((a0 + i, a0 + (i + 1) % na, b0 + j))
            faces.append((a0 + ((j + 1) * ratio) % na, b0 + (j + 1) % nb, b0 + j))
    F = np.asarray(faces)
    e1 = xy[F[:, 1]] - xy[F[:, 0]]
    e2 = xy[F[:, 2]] - xy[F[:, 0]]
    down = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) < 0
    F[down] = F[down][:, [0, 2, 1]]  # every face points up (+Z)
    faces = F.tolist()

    co = np.column_stack([xy, z]).astype(np.float32)
    mesh = bpy.data.meshes.new("Backdrop_Ring")
    mesh.from_pydata(co.tolist(), [], faces)
    mesh.update()
    try:
        mesh.shade_smooth()
    except AttributeError:
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
    add_world_uv(mesh, xy.astype(np.float32))

    # attributes: own fields blended from the exact edge values over the first 6 m
    nrm = np.zeros(len(co) * 3, dtype=np.float32)
    mesh.vertex_normals.foreach_get("vector", nrm)
    nrm = nrm.reshape(-1, 3)
    w6 = np.clip(dist / 6.0, 0, 1)
    own_moist = np.clip(0.15 + 0.55 * (noise_moisture(X, Y, seed) - 0.5) + 0.2, 0, 1)
    own_north = np.clip((nrm[:, 1] / np.maximum(nrm[:, 2], 1e-3)) / np.tan(np.radians(12.0)), 0, 1)
    slope = np.degrees(np.arccos(np.clip(nrm[:, 2], -1, 1)))

    # trails that exit the world continue straight outward and fade out after ~30 m
    zones = json.loads((LAYOUT / "trails.json").read_text())
    width = {t["name"]: t["width_m"] for t in zones["trails"]}
    trail = np.full(len(co), 99.0)
    for e in zones["network"]["exits"]:
        p = np.array(e["point"])
        out = np.sign(p) * (np.abs(p) >= half - 1e-6)
        out = out / max(np.linalg.norm(out), 1e-9)
        rel = xy - p
        along = rel @ out
        lat = np.abs(rel @ np.array([-out[1], out[0]]))
        dtr = lat - width.get(e["trail"], 2.4) / 2 + np.clip(along - 12.0, 0, None) * 0.12
        trail = np.where(along >= -0.5, np.minimum(trail, dtr), trail)
    edge_trail = _edge_sample(trail_t, frac)
    trail = np.minimum(edge_trail * (1 - w6) + 99.0 * w6, trail)
    trail[: m] = trail_t

    def setf(name, vals):
        a = mesh.attributes.get(name) or mesh.attributes.new(name, "FLOAT", "POINT")
        a.data.foreach_set("value", np.asarray(vals, dtype=np.float32))

    setf("sf_moisture", _edge_sample(moist_t, frac) * (1 - w6) + own_moist * w6)
    setf("sf_north", _edge_sample(north_t, frac) * (1 - w6) + own_north * w6)
    setf("sf_slope_deg", slope)
    setf("sf_trail_edge_dist", trail)
    setf("sf_pad_sdf", np.full(len(co), 99.0))
    setf("sf_clearing_norm", np.full(len(co), 99.0))
    setf("sf_canopy_cover", np.full(len(co), 0.5))

    # inner-ring normals = terrain edge normals -> no visible shading seam
    tn = np.zeros(len(terrain_obj.data.vertices) * 3, dtype=np.float32)
    terrain_obj.data.vertex_normals.foreach_get("vector", tn)
    tn = tn.reshape(-1, 3)
    nrm[:m] = tn[bn[:, 0] * n + bn[:, 1]]
    mesh.normals_split_custom_set_from_vertices(nrm.tolist())
    mesh.materials.append(mat)

    obj = bpy.data.objects.new("Backdrop_Ring", mesh)
    obj["sf_id"] = "backdrop_ring"
    obj["sf_class"] = "backdrop"
    obj["sf_semantic_id"] = 90
    obj["sf_physics"] = "none"
    col.objects.link(obj)
    err = float(np.max(np.abs(co[:m, 2].astype(np.float64) - edge_h)))
    xy_err = float(np.max(np.abs(co[:m, :2] - np.stack([-half + bn[:, 1] * dx, -half + bn[:, 0] * dx], 1))))
    return obj, {
        "vertices": int(len(co)),
        "triangles": int(len(faces)),
        "outer_extent_m": half + RING_OFFSETS[-1][0],
        "seam_max_abs_err_m": err,
        "seam_xy_max_err_m": xy_err,
        "rise_m": BACKDROP_RISE_M,
    }
