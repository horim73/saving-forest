"""Arrays, hashing, measurement and output of generated trees (Stage A)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .colliders import containment, fit_extra_stem, fit_trunk_colliders, mujoco_geoms, obstruction_records, trunk_surface_points
from .growth import KIND_CODES, Tree

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPORT_DIR = REPO_ROOT / "forest" / "exports" / "trees"


def to_arrays(tree: Tree) -> dict[str, np.ndarray]:
    offs = np.cumsum([0] + [len(s.pts) for s in tree.stems]).astype(np.int64)
    a = {
        "stem_offset": offs,
        "stem_level": np.array([s.level for s in tree.stems], dtype=np.int16),
        "stem_parent": np.array([s.parent for s in tree.stems], dtype=np.int32),
        "stem_pidx": np.array([s.pidx for s in tree.stems], dtype=np.float64),
        "stem_kind": np.array([KIND_CODES[s.kind] for s in tree.stems], dtype=np.int16),
        "stem_tag": np.array([s.tag for s in tree.stems], dtype=np.float64),
        "pts": np.concatenate([s.pts for s in tree.stems]).astype(np.float64),
        "rad": np.concatenate([s.rad for s in tree.stems]).astype(np.float64),
    }
    for prefix, d in (("leaf", tree.leaves), ("shoot", tree.shoots)):
        for k, v in d.items():
            a[f"{prefix}_{k}"] = np.ascontiguousarray(v)
    return a


def content_hash(arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays):
        v = np.ascontiguousarray(arrays[k])
        h.update(k.encode())
        h.update(str(v.dtype).encode())
        h.update(str(v.shape).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def measure(arrays: dict, meta: dict) -> dict:
    off, pts, rad = arrays["stem_offset"], arrays["pts"], arrays["rad"]
    trunk = pts[off[0] : off[1]]
    trunk_r = rad[off[0] : off[1]]
    fol_key = "leaf" if "leaf_pos" in arrays else "shoot"
    fp = arrays[f"{fol_key}_pos"]
    fsize = arrays["leaf_size"] if fol_key == "leaf" else arrays["shoot_length"]
    base_xy = trunk[np.argmin(np.abs(trunk[:, 2]))][:2]
    r_fol = np.hypot(fp[:, 0] - base_xy[0], fp[:, 1] - base_xy[1])
    lv, kd = arrays["stem_level"], arrays["stem_kind"]
    l1_live = [i for i in range(len(lv)) if lv[i] == 1 and kd[i] == KIND_CODES["branch"]]
    first_branch = min(float(pts[off[i], 2]) for i in l1_live)
    f13 = 1.0 + meta["flare"]["amp"] * np.exp(-1.3 / meta["flare"]["height_m"])
    return {
        "height_m": round(float(max(pts[:, 2].max(), (fp[:, 2] + 0.5 * fsize).max())), 3),
        "dbh_m": round(float(2.0 * np.interp(1.3, trunk[:, 2], trunk_r) * f13), 4),
        "crown_base_m": round(float(np.percentile(fp[:, 2], 2)), 3),
        "crown_radius_m": round(float(np.percentile(r_fol, 98)), 3),
        "crown_diameter_m": round(float(2 * np.percentile(r_fol, 98)), 3),
        "first_live_branch_m": round(first_branch, 3),
        "base_sink_m": round(meta["base_sink_m"], 4),
        "n_stems": int(len(lv)),
        "n_stems_by_level": {int(k): int((lv == k).sum()) for k in np.unique(lv)},
        "n_dead_stubs": int((kd == KIND_CODES["stub"]).sum()),
        f"n_{fol_key}_cards": int(len(fp)),
    }


def build_record(tree: Tree, cfg: dict, robot: dict) -> tuple[dict, dict]:
    arrays = to_arrays(tree)
    meta = tree.meta
    meas = measure(arrays, meta)
    off = arrays["stem_offset"]
    tp, tr = arrays["pts"][off[0] : off[1]], arrays["rad"][off[0] : off[1]]
    caps = fit_trunk_colliders(tp, tr, meta["flare"], meta["flare_phase"], meta["base_sink_m"],
                               meas["first_live_branch_m"], meas["height_m"])
    band = trunk_surface_points(tp, tr, meta["flare"], meta["flare_phase"], 0.2, 1.5, dz=0.02)
    # second level-0 stems (twin stem / forked leader): own capsule chains, covered band included
    main_caps, main_band, extra = list(caps), band, []
    z_top = max(c["fromto"][5] for c in caps)
    for sid in range(1, len(off) - 1):
        if int(arrays["stem_kind"][sid]) != 0:
            continue
        sp_, sr_ = arrays["pts"][off[sid] : off[sid + 1]], arrays["rad"][off[sid] : off[sid + 1]]
        fcaps = fit_extra_stem(sp_, sr_, meta["flare"], meta["flare_phase"], z_top)
        caps += fcaps
        zlo = max(0.2, float(sp_[0, 2]) + 0.15)  # skip the junction inside the main stem
        if zlo < 1.5:
            fb = trunk_surface_points(sp_, sr_, meta["flare"], meta["flare_phase"], zlo, 1.5, dz=0.02)
            band = np.concatenate([band, fb])
            extra.append((fcaps, fb))
    obs = obstruction_records(arrays, cfg["generator"], robot)
    rec = {
        "id": tree.vid,
        "species": tree.species,
        "latin": meta["latin"],
        "sf_class": "tree",
        "sf_semantic_id": meta["semantic_id"],
        "generator_version": meta["generator_version"],
        "skeleton_sha256": content_hash(arrays),
        "targets": {k: round(v, 4) if isinstance(v, float) else v for k, v in meta.items() if k.endswith("_target_m")},
        "variation": {k: round(meta[k], 3) for k in ("lean_deg", "lean_az_deg", "asymmetry", "asymmetry_az_deg")},
        "measured_stage_a": meas,
        "trunk_model": {"flare": meta["flare"], "flare_phase": round(meta["flare_phase"], 6)},
        "colliders": caps,
        "collider_containment_model": _containment_per_stem(caps, band, main_caps, main_band, extra),
        "mujoco": {"geoms": mujoco_geoms(caps), "note": "static geoms in tree-local frame; instance transform applied in the placement and physics steps"},
        "obstructions": obs,
        "lod_policy": "colliders are per variant and identical for every LOD",
        "age_class": meta.get("age_class", "mature"),
        "form": meta.get("form", "single stem"),
        "fork": meta.get("fork"),
    }
    return rec, arrays


def _containment_per_stem(all_caps, all_band, main_caps, main_band, extra) -> dict:
    """Coverage against every capsule (a point is covered by any of them); over-coverage per stem against
    that stem's own capsules (otherwise a twin's second stem would be scored against the thick main stem)."""
    out = containment(all_caps, all_band)
    parts = [(containment(main_caps, main_band), len(main_band))]
    parts += [(containment(fc, fb), len(fb)) for fc, fb in extra if fc]
    n = sum(w for _, w in parts)
    out["mean_overcoverage_m"] = float(sum(p["mean_overcoverage_m"] * w for p, w in parts) / max(n, 1))
    out["per_stem_overcoverage_m"] = [round(p["mean_overcoverage_m"], 4) for p, _ in parts]
    return out


def write(rec: dict, arrays: dict, out_root: Path = EXPORT_DIR) -> Path:
    d = out_root / rec["id"]
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "skeleton.npz", **arrays)
    (d / "tree.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return d


def load_arrays(vid: str, root: Path = EXPORT_DIR) -> dict[str, np.ndarray]:
    with np.load(root / vid / "skeleton.npz") as z:
        return {k: z[k] for k in z.files}
