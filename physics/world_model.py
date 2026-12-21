"""The forest as MuJoCo sees it: solid ground, trunks, rocks, logs, stumps, the cabin, and 40 loose bottles and cans.

Reads the layout (heights, 482 trees with 2,721 capsules, 83 rocks, logs and stumps with 113 shapes), the cabin parts, the litter items and
forest/config/physics.toml. scripts/export_physics_world.py writes the result to physics/exports/world.

Frame: z up, x east, y north, meters, the same as in Blender and in the layout. The height field sits at the origin.
"""

from __future__ import annotations

import hashlib
import json
import math
import tomllib
from pathlib import Path

import numpy as np

from forest.worldgen.config import REPO_ROOT
from forest.worldgen.mujoco_export import write_hfield_bin

PHYS = REPO_ROOT / "physics" / "exports"
OUT = PHYS / "world"
CFG = REPO_ROOT / "forest" / "config" / "physics.toml"
LAYOUT = REPO_ROOT / "forest" / "exports" / "layout"
CABIN = REPO_ROOT / "forest" / "exports" / "cabin" / "cabin_manifest.json"
LITTER = REPO_ROOT / "forest" / "exports" / "litter" / "litter_manifest.json"
XML_NAME = "forest_world.xml"
HFIELD = "terrain_hfield.bin"

CABIN_MATERIAL = {"trim": "cabin_wood", "planks": "cabin_wood", "door": "cabin_wood", "log_post": "cabin_wood", "endgrain": "cabin_wood",
                  "firewood": "cabin_wood", "floor_planks": "cabin_wood", "none": "cabin_wood", "deck": "cabin_deck", "stone": "cabin_stone",
                  "slate": "cabin_stone", "concrete": "cabin_concrete", "charger": "cabin_steel", "steel": "cabin_steel",
                  "bin_blue": "cabin_plastic", "bin_grey": "cabin_plastic", "bin_green": "cabin_plastic"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_physics_config(path: Path = CFG) -> dict:
    return tomllib.loads(Path(path).read_text())


def read_hfield(path: Path = PHYS / HFIELD) -> np.ndarray:
    with open(path, "rb") as fh:
        nrow, ncol = np.fromfile(fh, dtype=np.int32, count=2)
        return np.fromfile(fh, dtype=np.float32, count=int(nrow) * int(ncol)).reshape(int(nrow), int(ncol))


def refine_hfield(data: np.ndarray, k: int) -> np.ndarray:
    """Exact k-fold resampling of the piecewise-planar SW->NE heightfield surface (rows south->north, cols west->east).
    Coarse nodes are copied bit-identically; every fine node is the linear interpolation inside its coarse triangle."""
    if k == 1:
        return data
    n = data.shape[0]
    N = (n - 1) * k + 1
    I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    i, j = np.minimum(I // k, n - 2), np.minimum(J // k, n - 2)
    v, u = (I - i * k) / k, (J - j * k) / k
    z = data.astype(np.float64)
    z00, z01, z10, z11 = z[i, j], z[i, j + 1], z[i + 1, j], z[i + 1, j + 1]
    lower = u >= v  # SE triangle (SW, SE, NE)
    out = np.where(lower, z00 + u * (z01 - z00) + v * (z11 - z01), z00 + v * (z10 - z00) + u * (z11 - z10))
    out = out.astype(np.float32)
    out[::k, ::k] = data  # bit-identical coarse nodes
    return out


def hfield_asset(pc: dict) -> tuple[str, bytes]:
    k = int(pc.get("terrain", {}).get("hfield_refinement", 1))
    if k == 1:
        return HFIELD, (PHYS / HFIELD).read_bytes()
    data = refine_hfield(read_hfield(), k)
    blob = np.array(data.shape, dtype=np.int32).tobytes() + np.ascontiguousarray(data).tobytes()
    return f"terrain_hfield_x{k}.bin", blob


def write_ground() -> Path:
    """Write the ground for MuJoCo from the height grid of the layout. Returns the file the scene uses."""
    write_hfield_bin(np.load(LAYOUT / "heightfield.npy"), PHYS / HFIELD)
    name, blob = hfield_asset(load_physics_config())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / HFIELD).write_bytes((PHYS / HFIELD).read_bytes())
    (OUT / name).write_bytes(blob)
    return OUT / name


def f(v, n=6) -> str:
    return " ".join(f"{float(x):.{n}f}" for x in np.ravel(v))


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def yaw_pitch_quat(yaw_deg: float, pitch_deg: float):
    """R = Rz(yaw) @ Ry(pitch) (pitch > 0: the +X end goes down), as in forest/blender/common/cabin.py box_geom."""
    a, b = math.radians(yaw_deg) / 2, math.radians(pitch_deg) / 2
    return qmul((math.cos(a), 0.0, 0.0, math.sin(a)), (math.cos(b), 0.0, math.sin(b), 0.0))


def frame_quat(R: np.ndarray):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        v = [0.0, 0.0, 0.0]
        v[i] = 0.25 * s
        v[j] = (R[j, i] + R[i, j]) / s
        v[k] = (R[k, i] + R[i, k]) / s
        q = ((R[k, j] - R[j, k]) / s, *v)
    q = np.asarray(q) / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


# --------------------------------------------------------------------------- cabin colliders (exact shapes)


def cabin_shapes(cabin: dict) -> list[dict]:
    """One exact shape per cabin collider record, from its source part. Wall boxes cover the full log length (the cabin
    records stop at the crossing wall, leaving the 0.3 m saddle-notch log ends without a collider)."""
    parts = {p["name"]: p for p in cabin["parts"]}
    geo = cabin["geometry"]
    ext = {"x": cabin["spec"]["main"]["xmax"], "y": cabin["spec"]["main"]["ymax"]}
    out = []
    for c in cabin["colliders"]:
        p = parts[c["source"]]
        if p["kind"] == "box" and min(p["size"]) <= 1e-9:  # Not a valid collider
            out.append({"name": c["name"], "source": p["name"], "type": "degenerate", "size": p["size"],
                        "note": "zero-extent cabin part (3rd porch tread at pad level); skipped, reported"})
            continue
        mat = CABIN_MATERIAL[p["material"]] if p["material"] != "none" else ("cabin_stone" if "fireplace" in p["name"] else "cabin_wood")
        rec = {"name": c["name"], "source": p["name"], "material": mat, "group": p["group"]}
        k = p["kind"]
        if k == "box":
            center, size = list(p["center"]), list(p["size"])
            if p["name"].startswith("CABIN_wallcol_"):
                wname = p["name"].split("_")[2]
                axis = 0 if wname in ("S", "N") else 1
                lo, hi = center[axis] - size[axis] / 2, center[axis] + size[axis] / 2
                e = ext["x"] if axis == 0 else ext["y"]
                if abs(lo + e - geo["notch_m"]) < 1e-6:
                    lo = -e
                if abs(hi - e + geo["notch_m"]) < 1e-6:
                    hi = e
                center[axis], size[axis] = (lo + hi) / 2, hi - lo
                rec["change"] = "extended over the saddle-notch log ends"
            rec.update(type="box", pos=center, size=[s / 2 for s in size], quat=list(yaw_pitch_quat(p.get("yaw", 0.0), p.get("pitch", 0.0))))
        elif k == "slab":
            top = np.asarray(p["corners"], dtype=np.float64)
            n = np.cross(top[1] - top[0], top[3] - top[0])
            n = n / np.linalg.norm(n)
            if n[2] < 0:
                n = -n
            ex, ey = top[1] - top[0], top[3] - top[0]
            R = np.stack([ex / np.linalg.norm(ex), ey / np.linalg.norm(ey), n], 1)
            if np.linalg.det(R) < 0:
                R[:, 1] = -R[:, 1]
            cen = top.mean(0) - n * p["thickness"] / 2
            rec.update(type="box", pos=cen.tolist(), size=[np.linalg.norm(ex) / 2, np.linalg.norm(ey) / 2, p["thickness"] / 2],
                       quat=frame_quat(R).tolist())
        elif k == "log":
            r, a0, a1, cc, z = p["r"], p["a0"], p["a1"], p["c"], p["z"]
            ft = [a0, cc, z, a1, cc, z] if p["axis"] == "x" else [cc, a0, z, cc, a1, z]
            rec.update(type="cylinder", fromto=ft, size=[r])
        elif k == "cyl":
            (x, y, z0), r, h = p["center"], p["r"], p["h"]
            rec.update(type="cylinder", fromto=[x, y, z0, x, y, z0 + h], size=[r])
        elif k == "wedge":
            x0, x1, y0, y1, zh, zl, zb = (p[q] for q in ("x0", "x1", "y0", "y1", "z_hi", "z_lo", "z_base"))
            V = [(x0, y0, zb), (x1, y0, zb), (x1, y1, zb), (x0, y1, zb), (x0, y0, zh), (x1, y0, zl), (x1, y1, zl), (x0, y1, zh)]
            rec.update(type="mesh", vertices=[list(v) for v in V], slope_deg=math.degrees(math.atan((zh - zl) / (x1 - x0))))
        else:
            raise ValueError(f"unsupported cabin collider kind {k}")
        out.append(rec)
    return out


# --------------------------------------------------------------------------- litter


BOTTLE_COMPOUND = [  # (local z centre, half height, radius) along the bottle axis; visual lathe in forest/blender/common/litter.py
    (-0.102, 0.003, 0.0285),  # base bevel z -0.105 .. -0.099 (visual r 0.026 -> 0.033)
    (-0.027, 0.072, 0.033),   # body z -0.099 .. 0.045 (visual r 0.033)
    (0.0535, 0.0085, 0.0305), # upper shoulder z 0.045 .. 0.062 (visual 0.0325 -> 0.0295)
    (0.068, 0.006, 0.025),    # lower shoulder z 0.062 .. 0.074 (visual 0.0295 -> 0.023)
    (0.0895, 0.0155, 0.015),  # neck + cap z 0.074 .. 0.105 (visual neck 0.0135, cap 0.015)
]


def litter_body(it: dict, pc: dict) -> dict:
    lc = pc["litter"]
    m = it["sf_physics"]["mass_kg"]
    r, h = it["dims_m"]["radius"], it["dims_m"]["height"]
    geoms = []
    if it["type"] == "bottle" and lc["collider"] == "compound":
        geoms = [{"type": "cylinder", "pos": [0, 0, zc], "size": [rr, hh]} for zc, hh, rr in BOTTLE_COMPOUND]
    elif it["state"] == "crushed":
        r = lc["crushed_radius_m"]
        geoms = [{"type": "cylinder", "pos": [0, 0, 0], "size": [r, h / 2]}]
    else:
        geoms = [{"type": "cylinder", "pos": [0, 0, 0], "size": [r, h / 2]}]
    from forest.worldgen.litter import thin_cylinder_inertia

    inertia = thin_cylinder_inertia(m, r, h)
    return {"name": it["name"], "pos": it["location"], "quat": it["rotation_quat_wxyz"], "mass": m, "inertia": inertia,
            "com": [0.0, 0.0, 0.0], "geoms": geoms, "type": it["type"], "state": it["state"], "variant": it["variant"]}


# --------------------------------------------------------------------------- xml


def build(pc: dict | None = None, extra_bodies: str = "", litter: bool = True, hfield_file: str | None = None) -> tuple[str, dict]:
    pc = pc or load_physics_config()
    hfield_file = hfield_asset(pc)[0] if hfield_file is None else hfield_file
    P, C, F, G, B = pc["physics"], pc["contact"], pc["friction"], pc["groups"], pc["boundary"]
    meta = json.loads((LAYOUT / "heightfield.json").read_text())
    doc = json.loads((LAYOUT / "placements.json").read_text())
    cabin = json.loads(CABIN.read_text())
    lit = json.loads(LITTER.read_text())
    half, rng = meta["half_extent_m"], meta["elevation_range_m"]
    fr = lambda k: f(F[k], 4)  # noqa: E731
    sref, simp = f(C["solref"], 4), f(C["solimp"], 4)
    static = f'contype="1" conaffinity="2" group="{G["static"]}" solref="{sref}" solimp="{simp}"'
    L = ['<mujoco model="saving_forest_world_c7">',
         f'  <!-- Generated by scripts/export_physics_world.py (physics/world_model.py), physics {P["version"]}.',
         f'       Frame: Z up, +X east, +Y north, metres. heightfield sha16 {meta["heightfield_sha16"]}. -->',
         '  <compiler angle="radian" autolimits="true" inertiafromgeom="auto"/>',
         f'  <option timestep="{P["timestep"]}" integrator="{P["integrator"]}" cone="{P["cone"]}" impratio="{P["impratio"]}" '
         f'solver="{P["solver"]}" iterations="{P["iterations"]}" tolerance="{P["tolerance"]}" gravity="{f(P["gravity"], 3)}"/>',
         '  <size memory="256M"/>',
         '  <visual><global offwidth="1600" offheight="1000"/><map znear="0.01" zfar="800"/><quality shadowsize="4096"/></visual>',
         '  <asset>',
         f'    <hfield name="terrain" file="{hfield_file}" size="{half} {half} {rng:.6f} 1.0"/>']
    counts = {"trees": 0, "tree_geoms": 0, "obstacles": 0, "obstacle_geoms": 0, "cabin_geoms": 0, "boundary_walls": 4, "litter_bodies": 0}
    rocks = []
    for o in doc["obstacles"]:
        for k, g in enumerate(o["sf_physics"]["geoms_world"]):
            if g["type"] == "mesh":
                mn = f'{o["name"]}_hull{k}'
                L.append(f'    <mesh name="{mn}" vertex="{f(g["vertices_world"], 5)}"/>')
                rocks.append(mn)
    shapes = cabin_shapes(cabin)
    for s in shapes:
        if s["type"] == "mesh":
            L.append(f'    <mesh name="{s["name"]}_mesh" vertex="{f(s["vertices"], 6)}"/>')
    L += ['  </asset>', '  <worldbody>',
          '    <light name="sun" directional="true" pos="0 0 80" dir="0.45 -0.55 -1" diffuse="0.8 0.78 0.72"/>',
          f'    <geom name="terrain" type="hfield" hfield="terrain" pos="0 0 0" friction="{fr("terrain")}" contype="1" conaffinity="2" '
          f'group="{G["terrain"]}" solref="{sref}" solimp="{simp}" rgba="0.36 0.47 0.27 1"/>']
    for t in doc["trees"]:
        counts["trees"] += 1
        for k, g in enumerate(t["sf_physics"]["geoms_world"]):
            L.append(f'    <geom name="{t["name"]}_c{k}" type="capsule" fromto="{f(g["fromto"], 5)}" size="{g["radius"]:.5f}" '
                     f'friction="{fr("tree")}" {static} rgba="0.45 0.33 0.22 1"/>')
            counts["tree_geoms"] += 1
    for o in doc["obstacles"]:
        counts["obstacles"] += 1
        for k, g in enumerate(o["sf_physics"]["geoms_world"]):
            nm = f'{o["name"]}_c{k}'
            if g["type"] == "mesh":
                L.append(f'    <geom name="{nm}" type="mesh" mesh="{o["name"]}_hull{k}" friction="{fr("obstacle")}" {static} rgba="0.5 0.5 0.48 1"/>')
            else:
                L.append(f'    <geom name="{nm}" type="{g["type"]}" fromto="{f(g["fromto"], 5)}" size="{g["radius"]:.5f}" '
                         f'friction="{fr("obstacle")}" {static} rgba="0.4 0.3 0.2 1"/>')
            counts["obstacle_geoms"] += 1
    counts["cabin_records"] = len(shapes)
    counts["cabin_degenerate_skipped"] = sum(s["type"] == "degenerate" for s in shapes)
    for s in shapes:
        if s["type"] == "degenerate":
            continue
        fr_s = fr(s["material"])
        if s["type"] == "box":
            L.append(f'    <geom name="{s["name"]}" type="box" pos="{f(s["pos"])}" size="{f(s["size"])}" quat="{f(s["quat"], 8)}" '
                     f'friction="{fr_s}" {static} rgba="0.55 0.4 0.25 1"/>')
        elif s["type"] == "cylinder":
            L.append(f'    <geom name="{s["name"]}" type="cylinder" fromto="{f(s["fromto"])}" size="{s["size"][0]:.6f}" '
                     f'friction="{fr_s}" {static} rgba="0.5 0.35 0.2 1"/>')
        else:
            L.append(f'    <geom name="{s["name"]}" type="mesh" mesh="{s["name"]}_mesh" friction="{fr_s}" {static} rgba="0.6 0.55 0.45 1"/>')
        counts["cabin_geoms"] += 1
    ztop = float(meta["z_max_m"]) + B["height_above_max_terrain_m"]
    zb = -B["depth_below_zero_m"]
    t2 = B["thickness_m"] / 2
    hz, cz = (ztop - zb) / 2, (ztop + zb) / 2
    for nm, pos, size in (("BOUNDARY_E", (half + t2, 0, cz), (t2, half + 2 * t2, hz)), ("BOUNDARY_W", (-half - t2, 0, cz), (t2, half + 2 * t2, hz)),
                          ("BOUNDARY_N", (0, half + t2, cz), (half + 2 * t2, t2, hz)), ("BOUNDARY_S", (0, -half - t2, cz), (half + 2 * t2, t2, hz))):
        L.append(f'    <geom name="{nm}" type="box" pos="{f(pos)}" size="{f(size)}" friction="{fr("boundary")}" contype="1" conaffinity="2" '
                 f'group="{G["boundary"]}" rgba="0.9 0.2 0.2 0.15"/>')
    lit_recs = []
    if litter:
        lc = pc["litter"]
        for it in lit["items"]:
            b = litter_body(it, pc)
            lit_recs.append(b)
            L.append(f'    <body name="{b["name"]}" pos="{f(b["pos"])}" quat="{f(b["quat"], 8)}">')
            L.append('      <freejoint/>')
            L.append(f'      <inertial pos="{f(b["com"])}" mass="{b["mass"]}" diaginertia="{f(b["inertia"], 10)}"/>')
            for k, g in enumerate(b["geoms"]):
                L.append(f'      <geom name="{b["name"]}_g{k}" type="cylinder" pos="{f(g["pos"])}" size="{f(g["size"])}" '
                         f'friction="{f(lc["friction"], 4)}" condim="{lc["condim"]}" priority="{lc["priority"]}" contype="2" conaffinity="3" '
                         f'group="{G["litter"]}" solref="{sref}" solimp="{simp}" rgba="{"0.3 0.6 0.9 1" if b["type"] == "bottle" else "0.8 0.2 0.15 1"}"/>')
            L.append('    </body>')
            counts["litter_bodies"] += 1
    L.append(extra_bodies)
    L += ['  </worldbody>', '</mujoco>', '']
    xml = "\n".join(L)
    info = {"counts": counts, "cabin_shapes": shapes, "litter_bodies": lit_recs, "rock_meshes": len(rocks), "boundary_top_z": ztop,
            "boundary_bottom_z": zb}
    return xml, info


_ASSET_CACHE: dict = {}


def load(xml: str, pc: dict | None = None):
    """Compile an exported / test XML with its (possibly refined) heightfield asset."""
    import mujoco

    pc = pc or load_physics_config()
    key = int(pc.get("terrain", {}).get("hfield_refinement", 1))
    if key not in _ASSET_CACHE:
        _ASSET_CACHE[key] = hfield_asset(pc)
    name, blob = _ASSET_CACHE[key]
    assets = {name: blob, HFIELD: (PHYS / HFIELD).read_bytes()}
    m = mujoco.MjModel.from_xml_string(xml, assets)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d
