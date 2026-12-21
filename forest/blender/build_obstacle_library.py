"""Processed obstacle library (rocks, fallen logs, stumps) from the pinned Poly Haven downloads.

Run (headless, after `uv run python scripts/fetch_assets.py --group obstacles`):
    "$BLENDER" -b --factory-startup --disable-autoexec --python forest/blender/build_obstacle_library.py

The original downloads in forest/assets/downloads/poly_haven/<slug>/ are never modified. Only the needed
mesh objects are *appended* (data only: no text blocks, worlds or scripts) from each original .blend. Each source
mesh then gets the same processing:
    - the object transform is baked into a mesh copy (identity object transform);
    - XY is recentred on the bounding-box centre;
    - the authored ground plane z = 0 is kept (Poly Haven scans are authored on the ground);
    - logs keep their long axis along +X.
Per variant, from the actual mesh vertices (numpy):
    contact      ground-contact outline (vertices at the authored ground plane), used to keep objects from floating
    footprint    2D convex hull of the mesh below 0.85 m, used for clearances
    proxy        MuJoCo collision proxy: rock = convex hull of <= 64 vertices (MuJoCo builds the hull); log = capsule
                 chain along the fitted axis; stump = vertical cylinder over the stem (root flares are recorded as a
                 low soft footprint)
    coverage     share of mesh vertices in the robot band (0.15-0.85 m) inside the proxy, and the outside distances
Outputs:
    forest/assets/library/obstacles.blend      collections SRC_<CLASS>_<id> under 99_Asset_Sources
    forest/assets/obstacle_catalog.json         variants, provenance (source sha256), proxies, budgets
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

REPO = Path(__file__).resolve().parents[2]
DL = REPO / "forest" / "assets" / "downloads" / "poly_haven"
LIB = REPO / "forest" / "assets" / "library" / "obstacles.blend"
CATALOG = REPO / "forest" / "assets" / "obstacle_catalog.json"
CHECKSUMS = REPO / "forest" / "assets" / "asset_checksums.json"
ROBOT_BAND = (0.15, 0.85)  # step height .. robot height + clearance margin (world.toml [robot_envelope])
HULL_MAX = 128  # convex-hull meshes <= 128 vertices
SEMANTIC = {"rock": 30, "log": 31, "stump": 32}

# variant id -> (class, family, source slug, source object, log capsule segments)
VARIANTS = {}
for k in range(1, 7):
    VARIANTS[f"rock_mossset_v{k:02d}"] = ("rock", "mossset", "rock_moss_set_01", f"rock_moss_set_01_rock{k:02d}", 0)
for k in range(7, 14):
    VARIANTS[f"rock_mossset_v{k:02d}"] = ("rock", "mossset", "rock_moss_set_02", f"rock_moss_set_02_rock{k:02d}", 0)
VARIANTS["rock_boulder_v01"] = ("rock", "boulder", "boulder_01", "boulder_01_LOD0", 0)
VARIANTS["log_deadtrunk_v01"] = ("log", "deadtrunk", "dead_tree_trunk", "dead_tree_trunk", 2)
VARIANTS["log_deadtrunk_v02"] = ("log", "deadtrunk", "dead_tree_trunk_02", "dead_tree_trunk_02_LOD0", 3)
VARIANTS["stump_treestump_v01"] = ("stump", "treestump", "tree_stump_01", "tree_stump_01", 0)
VARIANTS["stump_treestump_v02"] = ("stump", "treestump", "tree_stump_02", "tree_stump_02", 0)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fps(P: np.ndarray, k: int) -> np.ndarray:
    """Deterministic farthest-point sampling (start at the point farthest from the centroid)."""
    if len(P) <= k:
        return np.arange(len(P))
    c = P.mean(0)
    idx = [int(np.argmax(((P - c) ** 2).sum(1)))]
    d = ((P - P[idx[0]]) ** 2).sum(1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        idx.append(i)
        d = np.minimum(d, ((P - P[i]) ** 2).sum(1))
    return np.array(sorted(idx))


def hull2d(P: np.ndarray) -> np.ndarray:
    """Monotone-chain 2D convex hull (counter-clockwise), returns indices."""
    order = np.lexsort((P[:, 1], P[:, 0]))
    pts = [int(i) for i in order]

    def cross(o, a, b):
        return (P[a, 0] - P[o, 0]) * (P[b, 1] - P[o, 1]) - (P[a, 1] - P[o, 1]) * (P[b, 0] - P[o, 0])

    lower, upper = [], []
    for i in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= 0:
            lower.pop()
        lower.append(i)
    for i in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= 0:
            upper.pop()
        upper.append(i)
    return np.array(lower[:-1] + upper[:-1])


def hull3d(P: np.ndarray):
    """Convex hull via bmesh: (hull vertex coords, face planes (n, d) with n.x <= d inside)."""
    bm = bmesh.new()
    for p in P:
        bm.verts.new(p)
    res = bmesh.ops.convex_hull(bm, input=list(bm.verts))
    for v in res["geom_interior"] + res["geom_unused"]:
        if isinstance(v, bmesh.types.BMVert) and v.is_valid:
            bm.verts.remove(v)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    V = np.array([v.co[:] for v in bm.verts])
    planes = []
    for f in bm.faces:
        n = np.array(f.normal[:])
        planes.append((n, float(n @ np.array(f.verts[0].co[:]))))
    bm.free()
    return V, planes


def outside_dist(Q: np.ndarray, planes) -> np.ndarray:
    N = np.array([p[0] for p in planes])
    D = np.array([p[1] for p in planes])
    return np.max(Q @ N.T - D[None], axis=1)  # > 0 outside the hull


def seg_dist(Q, a, b):
    ab = b - a
    t = np.clip(((Q - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(Q - (a + t[:, None] * ab), axis=1)


_APPENDED: dict[str, dict] = {}


def branch_stub_capsules(V: np.ndarray, stem: list[dict], gap: float = 0.08, voxel: float = 0.1, min_pts: int = 25) -> list[dict]:
    """Extra capsules for branch stubs / root plates of a log that stick out of the stem capsules above the step height.
    Outside vertices are grouped by 26-connected voxels; each group gets a capsule from the nearest stem-axis point to
    its farthest vertex (radius = 80th percentile distance of the group to that segment)."""
    d = np.min([seg_dist(V, np.array(c["fromto"][:3]), np.array(c["fromto"][3:])) - c["radius"] for c in stem], axis=0)
    out = V[(d > gap) & (V[:, 2] > ROBOT_BAND[0])]
    if len(out) == 0:
        return []
    keys = np.floor(out / voxel).astype(np.int64)
    cells = {tuple(k) for k in keys}
    label, groups = {}, []
    for c in sorted(cells):
        if c in label:
            continue
        stack, members = [c], []
        label[c] = len(groups)
        while stack:
            q = stack.pop()
            members.append(q)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        n = (q[0] + dx, q[1] + dy, q[2] + dz)
                        if n in cells and n not in label:
                            label[n] = len(groups)
                            stack.append(n)
        groups.append(members)
    gid = np.array([label[tuple(k)] for k in keys])
    caps = []
    for g in range(len(groups)):
        P = out[gid == g]
        if len(P) < min_pts:
            continue
        cen = P.mean(0)
        best = None
        for c in stem:  # nearest point on the stem axis to the group centroid
            a, b = np.array(c["fromto"][:3]), np.array(c["fromto"][3:])
            t = np.clip(((cen - a) @ (b - a)) / max((b - a) @ (b - a), 1e-12), 0, 1)
            q = a + t * (b - a)
            if best is None or np.linalg.norm(cen - q) < np.linalg.norm(cen - best):
                best = q
        tip = P[int(np.argmax(np.linalg.norm(P - best, axis=1)))]
        r = max(0.04, float(np.percentile(seg_dist(P, best, tip), 80)))
        v = tip - best
        L = float(np.linalg.norm(v))
        tip_in = best + v * max(L - r, 0.05) / max(L, 1e-9)  # cap ends at the stub tip
        caps.append({"type": "capsule", "role": "branch_stub", "fromto": [round(float(x), 5) for x in (*best, *tip_in)], "radius": round(r, 5)})
    return caps


def append_object(slug: str, name: str):
    """Append every needed object of one source file in a single call (shared materials / images, no duplicates)."""
    src = DL / slug / f"{slug}_2k.blend"
    if slug not in _APPENDED:
        names = sorted({v[3] for v in VARIANTS.values() if v[2] == slug})
        with bpy.data.libraries.load(str(src), link=False) as (data_from, data_to):
            missing = [n for n in names if n not in data_from.objects]
            if missing:
                raise RuntimeError(f"{missing} not in {src.name}")
            data_to.objects = names  # object + mesh + materials + images (never texts / scripts / worlds)
        _APPENDED[slug] = {o.name: o for o in data_to.objects}
    return _APPENDED[slug][name], src


def process(vid: str, spec, root) -> dict:
    cls, fam, slug, oname, nseg = spec
    o, src = append_object(slug, oname)
    me = o.data.copy()
    me.name = f"SRC_{cls.upper()}_{vid}"
    M = o.matrix_world.copy() if o.parent is None else o.matrix_world.copy()
    me.transform(M)
    V = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    cx, cy = (V[:, 0].min() + V[:, 0].max()) / 2, (V[:, 1].min() + V[:, 1].max()) / 2
    me.transform(Matrix.Translation((-cx, -cy, 0.0)))
    V[:, 0] -= cx
    V[:, 1] -= cy
    bpy.data.objects.remove(o, do_unlink=True)
    col = bpy.data.collections.new(f"SRC_{cls.upper()}_{vid}")
    root.children.link(col)
    obj = bpy.data.objects.new(f"SRC_{cls.upper()}_{vid}", me)
    col.objects.link(obj)
    obj["sf_class"] = cls
    obj["sf_semantic_id"] = SEMANTIC[cls]
    obj["sf_variant"] = vid
    obj["sf_source"] = f"poly_haven/{slug}#{oname}"
    obj.pass_index = SEMANTIC[cls]

    zmin, zmax = float(V[:, 2].min()), float(V[:, 2].max())
    tris = sum(len(p.vertices) - 2 for p in me.polygons)
    # ground-contact outline: vertices at the authored ground plane (z ~ 0), else the lowest band
    band = np.abs(V[:, 2]) <= 0.03
    if band.sum() < 8:
        band = V[:, 2] <= zmin + 0.04
    G = V[band]
    hi = hull2d(G[:, :2])
    C = G[hi]
    C = C[fps(C, 32)]
    # footprint: 2D hull of everything below the robot band top
    low = V[V[:, 2] <= ROBOT_BAND[1]]
    F = low[hull2d(low[:, :2])][:, :2]
    F = F[fps(F, 32)]
    F = F[hull2d(F)]  # keep CCW order after subsampling
    rec = {
        "id": vid, "class": cls, "family": fam, "sf_semantic_id": SEMANTIC[cls],
        "collection": col.name, "source": {"slug": slug, "object": oname, "file": f"downloads/poly_haven/{slug}/{slug}_2k.blend",
                                          "file_sha256": sha256(src)},
        "processing": {"baked_object_matrix": [list(r) for r in M], "recentre_xy_m": [round(-cx, 6), round(-cy, 6)]},
        "dimensions_m": {"x": round(float(np.ptp(V[:, 0])), 4), "y": round(float(np.ptp(V[:, 1])), 4),
                         "z_min": round(zmin, 4), "z_max": round(zmax, 4), "height_above_ground": round(zmax, 4)},
        "tris": int(tris), "verts": int(len(V)),
        "materials": [m.name for m in me.materials if m],
        "contact_local": [[round(float(c), 5) for c in p] for p in C],
        "footprint_xy_local": [[round(float(c), 5) for c in p] for p in F],
        "footprint_r_m": round(float(np.max(np.hypot(F[:, 0], F[:, 1]))), 4),
    }
    inband = V[(V[:, 2] >= ROBOT_BAND[0]) & (V[:, 2] <= ROBOT_BAND[1])]
    if cls == "rock":
        HV, _ = hull3d(V)
        R = HV[fps(HV, HULL_MAX)]
        RV, planes = hull3d(R)
        out = outside_dist(V, planes)
        rec["proxy"] = {"type": "mesh_convex_hull", "vertex_count": int(len(RV)),
                        "vertices_local": [[round(float(c), 5) for c in p] for p in RV]}
        cov_out = outside_dist(inband, planes) if len(inband) else np.zeros(1)
        rec["proxy_check"] = {"max_mesh_outside_m": round(float(out.max()), 4),
                              "band_inside_fraction_2cm": round(float((cov_out <= 0.02).mean()), 4),
                              "hull_volume_note": "inscribed in the true hull (subset of hull vertices)"}
    elif cls == "log":
        # PCA axis in XY (logs are authored along X), stations along it, capsule per segment
        X = V[:, 0]
        x0, x1 = float(X.min()), float(X.max())
        st = np.linspace(x0, x1, nseg + 1)
        centers, radii = [], []
        for k in range(nseg + 1):
            w = np.abs(X - st[k]) <= max(0.15, (x1 - x0) / nseg / 3)
            P = V[w]
            centers.append([st[k], float(np.median(P[:, 1])), float((np.percentile(P[:, 2], 10) + np.percentile(P[:, 2], 90)) / 2)])
        centers = np.array(centers)
        caps = []
        for k in range(nseg):
            a, b = centers[k].copy(), centers[k + 1].copy()
            seg = (X >= st[k] - 1e-9) & (X <= st[k + 1] + 1e-9)
            d = seg_dist(V[seg], a, b)
            r = float(np.percentile(d, 85))
            # keep the capsule caps inside the log ends
            if k == 0:
                a[0] = min(a[0] + r, b[0] - 0.05)
            if k == nseg - 1:
                b[0] = max(b[0] - r, a[0] + 0.05)
            caps.append({"type": "capsule", "role": "stem", "fromto": [round(float(v), 5) for v in (*a, *b)], "radius": round(r, 5)})
        caps += branch_stub_capsules(V, caps)
        rec["proxy"] = {"type": "capsule_chain", "geoms": caps}
        dmin = np.min([seg_dist(V, np.array(c["fromto"][:3]), np.array(c["fromto"][3:])) - c["radius"] for c in caps], axis=0)
        din = np.min([seg_dist(inband, np.array(c["fromto"][:3]), np.array(c["fromto"][3:])) - c["radius"] for c in caps], axis=0) if len(inband) else np.zeros(1)
        rec["proxy_check"] = {"max_mesh_outside_m": round(float(dmin.max()), 4), "p95_mesh_outside_m": round(float(np.percentile(dmin, 95)), 4),
                              "band_inside_fraction_2cm": round(float((din <= 0.02).mean()), 4)}
    else:  # stump
        stem = V[(V[:, 2] >= 0.12) & (V[:, 2] <= zmax - 0.03)]
        c = np.median(stem[:, :2], axis=0)
        r = float(np.percentile(np.hypot(stem[:, 0] - c[0], stem[:, 1] - c[1]), 85))
        top = float(np.percentile(V[:, 2], 99.5))
        rec["proxy"] = {"type": "cylinder", "geoms": [{"type": "cylinder", "fromto": [round(float(c[0]), 5), round(float(c[1]), 5), -0.10,
                                                                                         round(float(c[0]), 5), round(float(c[1]), 5), round(top, 5)],
                                                          "radius": round(r, 5)}],
                        "soft_root_flare": {"radius_m": rec["footprint_r_m"], "height_m": 0.15, "physics": "none (navigation cost only)"}}
        dz = np.hypot(V[:, 0] - c[0], V[:, 1] - c[1]) - r
        dz_in = np.hypot(inband[:, 0] - c[0], inband[:, 1] - c[1]) - r if len(inband) else np.zeros(1)
        rec["proxy_check"] = {"max_mesh_outside_m": round(float(dz.max()), 4), "band_inside_fraction_2cm": round(float((dz_in <= 0.02).mean()), 4),
                              "note": "root flares below the step height (0.15 m) are outside the cylinder by design"}
    rec["proxy_check"].update(outside_profile(V, rec))
    return rec


def proxy_distance(V: np.ndarray, rec: dict) -> np.ndarray:
    p = rec["proxy"]
    if p["type"] == "mesh_convex_hull":
        _, planes = hull3d(np.array(p["vertices_local"]))
        return outside_dist(V, planes)
    d = []
    for g in p["geoms"]:
        a, b = np.array(g["fromto"][:3]), np.array(g["fromto"][3:])
        if g["type"] == "capsule":
            d.append(seg_dist(V, a, b) - g["radius"])
        else:  # vertical cylinder
            rad = np.hypot(V[:, 0] - a[0], V[:, 1] - a[1]) - g["radius"]
            dz = np.maximum(a[2] - V[:, 2], V[:, 2] - b[2])
            d.append(np.maximum(rad, dz))
    return np.min(d, axis=0)


def outside_profile(V: np.ndarray, rec: dict) -> dict:
    """Where the mesh is outside the proxy by more than 5 cm (height above the authored ground)."""
    d = proxy_distance(V, rec)
    far = d > 0.05
    above_step = far & (V[:, 2] > ROBOT_BAND[0])
    return {"outside_5cm_fraction": round(float(far.mean()), 4),
            "outside_5cm_max_z_m": round(float(V[far, 2].max()), 4) if far.any() else None,
            "outside_5cm_above_step_fraction": round(float(above_step.mean()), 4),
            "outside_5cm_above_step_max_m": round(float(d[above_step].max()), 4) if above_step.any() else 0.0}


def main() -> int:
    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    root = bpy.data.collections.new("99_Asset_Sources")
    scene.collection.children.link(root)
    recs = {vid: process(vid, spec, root) for vid, spec in VARIANTS.items()}
    # textures used (original files, referenced relative to the library)
    images = {}
    for im in bpy.data.images:
        if not im.filepath:
            continue
        p = Path(bpy.path.abspath(im.filepath)).resolve()
        images[im.name] = {"path": str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p), "exists": p.exists(),
                           "px": list(im.size), "colorspace": im.colorspace_settings.name, "float": bool(im.is_float)}
    for t in list(bpy.data.texts):  # never carry scripts (none are appended; guard anyway)
        bpy.data.texts.remove(t)
    for w in list(bpy.data.worlds):
        bpy.data.worlds.remove(w)
    for im in list(bpy.data.images):
        if im.users == 0:
            bpy.data.images.remove(im)
    LIB.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(LIB), compress=True, relative_remap=True)
    Path(str(LIB) + "1").unlink(missing_ok=True)
    checks = json.loads(CHECKSUMS.read_text())
    cat = {
        "schema": "saving_forest.obstacle_catalog/1",
        "library_blend": str(LIB.relative_to(REPO)),
        "conventions": {
            "units": "m", "up": "+Z",
            "origin": "XY = bounding-box centre; z = 0 = the scan's authored ground plane",
            "logs": "long axis along +X", "naming": "instances ROCK_/LOG_/STUMP_<family>_v<NN>_<NNNN>",
            "instancing": "link SRC_<CLASS>_<id> from the library (single visual mesh per variant)",
            "proxies": "tree-local frame; MuJoCo: rock = mesh (convex hull of vertices_local), log = capsules, stump = cylinder",
        },
        "sources": {s: {"author": checks.get(f"poly_haven/{s}", {}).get("author"), "files": checks.get(f"poly_haven/{s}", {}).get("files")}
                    for s in sorted({v[2] for v in VARIANTS.values()})},
        "images": images,
        "variants": recs,
        "budget": {"unique_tris": int(sum(r["tris"] for r in recs.values())), "variants": len(recs),
                   "texture_files": len(images), "build_s": round(time.perf_counter() - t0, 1)},
    }
    CATALOG.write_text(json.dumps(cat, indent=1, sort_keys=True) + "\n")
    missing = [k for k, v in images.items() if not v["exists"]]
    print(f"OBSTACLE_LIBRARY variants {len(recs)} unique tris {cat['budget']['unique_tris']} images {len(images)} missing {missing}")
    for vid, r in recs.items():
        pc = r["proxy_check"]
        print(f"  {vid:22s} {r['tris']:7d} tris  {r['dimensions_m']['x']:.2f}x{r['dimensions_m']['y']:.2f}x{r['dimensions_m']['z_max']:.2f} m  "
              f"zmin {r['dimensions_m']['z_min']:.2f}  proxy {r['proxy']['type']}  out {pc['max_mesh_outside_m']:.3f}  band-in {pc['band_inside_fraction_2cm']:.3f}  "
              f"out>5cm {pc['outside_5cm_fraction']:.3f} maxz {pc['outside_5cm_max_z_m']}  above-step {pc['outside_5cm_above_step_fraction']:.4f} ({pc['outside_5cm_above_step_max_m']:.2f} m)")
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
