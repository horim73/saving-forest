"""Species-driven recursive tree growth (Stage A, numpy only).

Hybrid generator:
  * trunk + scaffold: Weber-Penn-style parametric stems (lean, sweep, phyllotaxis / whorls,
    per-level angles, tropism profiles, wobble);
  * crown filling: every level >= 1 grows inside a species crown envelope; twig spawning is limited
    by a voxel shade-competition grid (a space-colonization-style occupancy rule) and by crown
    exposure, so the crown becomes a light-exposed shell with bare inner branches and dead stubs
    below the live crown;
  * radii: pipe model r ~ load^(1/e) (load = number of downstream growing tips), calibrated so the
    trunk radius at 1.3 m equals DBH/2, blended with a linear stem taper.

All randomness comes from one PCG64 stream drawn in a fixed order -> byte-identical results.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .rng import make_rng, u
from .trunk import max_flare_factor
from .vec import UP, norm, perp, rotate, smoothstep

KIND_CODES = {"trunk": 0, "branch": 1, "twig": 2, "stub": 3}
GOLDEN = math.radians(137.5)


@dataclass
class Stem:
    sid: int
    level: int
    parent: int
    pidx: float  # attachment as fractional point index on the parent stem
    pts: np.ndarray
    kind: str
    tag: float  # random per scaffold branch (season clustering)
    rad: np.ndarray | None = None
    children: list = field(default_factory=list)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.pts, axis=0), axis=1).sum())

    def arc(self) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.pts, axis=0), axis=1))])

    def sample(self, s: float):
        """Point, tangent and fractional index at normalized arc length s."""
        a = self.arc()
        L = a[-1]
        x = np.clip(s, 0.0, 1.0) * L
        i = int(np.clip(np.searchsorted(a, x) - 1, 0, len(a) - 2))
        f = 0.0 if a[i + 1] == a[i] else (x - a[i]) / (a[i + 1] - a[i])
        p = self.pts[i] * (1 - f) + self.pts[i + 1] * f
        t = norm(self.pts[i + 1] - self.pts[i])
        return p, t, i + f


class Envelope:
    """Species crown envelope: allowed horizontal radius around the trunk axis vs height."""

    def __init__(self, H, zc0, R, shape, asym, asym_az, axis_fn):
        self.H, self.zc0, self.R, self.shape = H, zc0, R, shape
        self.asym, self.asym_az, self.axis = asym, asym_az, axis_fn

    def f(self, t: float) -> float:
        sh = self.shape
        if t > 1.08:
            return 0.0
        if "cone" in sh:
            v = max(0.0, 1.0 - t) ** sh["cone"]
        else:
            q = (t - sh["center"]) / sh["half"]
            v = math.sqrt(max(0.0, 1.0 - q * q))
        if t < 0.0:  # below the live crown: the envelope narrows quickly
            v *= max(0.0, 1.0 + t * 4.0)
        return max(v, sh["floor"]) if 0.0 <= t <= 1.0 else v

    def t(self, z: float) -> float:
        return (z - self.zc0) / max(self.H - self.zc0, 1e-6)

    def radius(self, z: float, az: float | None = None) -> float:
        a = 1.0 if az is None else 1.0 + self.asym * math.cos(az - self.asym_az)
        return self.R * self.f(self.t(z)) * a

    def exposure(self, p: np.ndarray) -> float:
        ax = self.axis(p[2])
        dx, dy = p[0] - ax[0], p[1] - ax[1]
        rr = self.radius(p[2], math.atan2(dy, dx))
        return math.hypot(dx, dy) / max(rr, 0.05)

    def outside(self, p: np.ndarray, margin: float = 1.15) -> bool:
        if p[2] > self.H + 0.5 or p[2] < -0.2:
            return True
        ax = self.axis(p[2])
        dx, dy = p[0] - ax[0], p[1] - ax[1]
        return math.hypot(dx, dy) > self.radius(p[2], math.atan2(dy, dx)) * margin + 0.15


class Tree:
    def __init__(self, species: str, vid: str):
        self.species, self.vid = species, vid
        self.stems: list[Stem] = []
        self.meta: dict = {}
        self.leaves: dict[str, np.ndarray] = {}
        self.shoots: dict[str, np.ndarray] = {}

    def add(self, level, parent, pidx, pts, kind, tag) -> Stem:
        s = Stem(len(self.stems), level, parent, pidx, np.asarray(pts, dtype=float), kind, tag)
        self.stems.append(s)
        if parent >= 0:
            self.stems[parent].children.append(s.sid)
        return s


# --------------------------------------------------------------------------- growth primitives


def grow(rng, start, d0, length, seg, trop, wobble_deg_per_m, env=None, flatten=0.0, clip=True, min_pts=2):
    """March a stem from start along d0. trop = (start, end) tropism per meter (+up)."""
    n = max(1, int(math.ceil(length / seg)))
    step = length / n
    pts = [np.asarray(start, dtype=float)]
    d = norm(np.asarray(d0, dtype=float))
    wob = math.radians(wobble_deg_per_m) * math.sqrt(step)
    for k in range(n):
        s = (k + 0.5) / n
        w = trop[0] + (trop[1] - trop[0]) * s
        d = d + UP * (w * step)
        if flatten:
            d = d.copy()
            d[2] *= max(0.0, 1.0 - flatten * step * 6.0)
        d = norm(d)
        ax = perp(d)
        ax = rotate(ax, d, rng.random() * 2 * math.pi)
        d = norm(rotate(d, ax, rng.normal(0.0, wob)))
        p = pts[-1] + d * step
        if clip and env is not None and len(pts) >= min_pts and env.outside(p):
            break
        pts.append(p)
    return np.array(pts)


def child_dir(t, angle, mode, phi, side_sign, rng):
    """Direction of a child at `angle` from parent tangent t."""
    ca, sa = math.cos(angle), math.sin(angle)
    if mode == "planar":  # children in the (t, horizontal side) plane -> flat sprays
        side = perp(t) * side_sign
        d = ca * t + sa * side
        d = d + UP * rng.normal(0.0, 0.12)
    elif mode == "hanging":  # below the parent, slightly to either side
        down = norm(-(UP - np.dot(UP, t) * t))
        side = perp(t) * side_sign
        d = ca * t + sa * norm(down + 0.35 * side)
    else:  # spiral phyllotaxis around t
        u1 = perp(t)
        u2 = np.cross(t, u1)
        d = ca * t + sa * (math.cos(phi) * u1 + math.sin(phi) * u2)
    return norm(d)


def trunk_axis_fn(pts: np.ndarray):
    z = pts[:, 2]

    def axis(zq: float):
        zq = min(max(zq, z[0]), z[-1])
        return np.array([np.interp(zq, z, pts[:, 0]), np.interp(zq, z, pts[:, 1])])

    return axis


# --------------------------------------------------------------------------- main entry


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def generate(cfg: dict, vid: str) -> Tree:
    var = next(v for v in cfg["variants"] if v["id"] == vid)
    sp_name = var["species"]
    sp = _deep_merge(cfg["species"][sp_name], var.get("overrides", {}))
    gen = cfg["generator"]
    rng = make_rng("saving-forest-tree", sp_name, vid, var["seed_tag"], gen["version"])
    tree = Tree(sp_name, vid)

    # ---- variant dimensions (drawn first, fixed order)
    H = u(rng, sp["height_m"])
    dbh = u(rng, sp["dbh_m"])
    zc0 = H * u(rng, sp["crown_base_frac"])
    R = u(rng, sp["crown_radius_m"])
    lean = math.radians(u(rng, sp["lean_deg"]))
    lean_az = rng.random() * 2 * math.pi
    sweep = u(rng, sp["sweep_m"])
    asym = u(rng, sp["asymmetry"])
    asym_az = rng.random() * 2 * math.pi
    flare_phase = rng.random() * 2 * math.pi
    r_flare = 0.5 * dbh * max_flare_factor(sp["flare"])
    sink = r_flare * math.tan(math.radians(gen["max_slope_deg"])) + gen["sink_margin_m"]

    # ---- trunk axis
    is_spruce = sp_name == "spruce"
    top = H if is_spruce else H * 0.93
    zs = np.arange(-sink, top, 0.25)
    zs = np.append(zs, top)
    lx = np.tan(lean) * np.maximum(zs, 0.0)
    sx = np.zeros_like(zs)
    sy = np.zeros_like(zs)
    for _ in range(3):
        lam = 4.0 + 9.0 * rng.random()
        ph1, ph2 = rng.random() * 2 * math.pi, rng.random() * 2 * math.pi
        amp = sweep * (0.4 + 0.6 * rng.random()) / 1.6
        sx += amp * np.sin(2 * math.pi * zs / lam + ph1)
        sy += amp * np.sin(2 * math.pi * zs / lam + ph2)
    ramp = smoothstep(zs, 0.0, 2.5)
    sx, sy = (sx - sx[0]) * ramp, (sy - sy[0]) * ramp
    tx = lx * math.cos(lean_az) + sx
    ty = lx * math.sin(lean_az) + sy
    trunk_pts = np.stack([tx, ty, zs], axis=1)
    trunk = tree.add(0, -1, 0.0, trunk_pts, "trunk", 0.0)
    axis_fn = trunk_axis_fn(trunk_pts)
    fork = sp.get("fork")
    trunk2 = None
    if fork:  # c3a-2: twin stem (birch) / forked leader (beech); a second level-0 stem
        fz = u(rng, fork["z_m"])
        fang = math.radians(u(rng, fork["angle_deg"]))
        faz = rng.random() * 2 * math.pi
        fdir = np.array([math.cos(faz), math.sin(faz), 0.0])
        # the main leader leans away from the fork above fz
        dz = np.maximum(zs - fz, 0.0)
        trunk_pts[:, 0] -= fdir[0] * dz * math.tan(0.45 * fang)
        trunk_pts[:, 1] -= fdir[1] * dz * math.tan(0.45 * fang)
        trunk.pts = trunk_pts
        k = int(np.searchsorted(zs, fz))
        p0 = trunk_pts[k]
        d0 = norm(math.cos(fang) * UP + math.sin(fang) * fdir)
        L2 = (top - p0[2]) * fork["length_frac"] / math.cos(fang)
        pts2 = grow(rng, p0, d0, L2, 0.25, (0.10, 0.20), 3.0, clip=False)
        trunk2 = tree.add(0, trunk.sid, float(k), pts2, "trunk", 0.0)
        axis_fn = trunk_axis_fn(trunk_pts)
        R *= fork.get("crown_scale", 1.0)

        def axis_fn(zq, _a=trunk_axis_fn(trunk_pts), _b=trunk_axis_fn(pts2), _fz=fz):  # noqa: F811
            return _a(zq) if zq < _fz else 0.5 * (_a(zq) + _b(zq))
    env = Envelope(H, zc0, R, sp["crown_shape"], asym, asym_az, axis_fn)

    def trunk_at(z):
        i = float(np.interp(z, zs, np.arange(len(zs))))
        k = int(min(max(math.floor(i), 0), len(zs) - 2))
        return trunk_pts[k] * (1 - (i - k)) + trunk_pts[k + 1] * (i - k), norm(trunk_pts[k + 1] - trunk_pts[k]), i

    # ---- dead stubs below the live crown (forest-grown self-pruning)
    st = sp["stubs"]
    z_lo, z_hi = 0.6, zc0 - 0.25
    n_stub = int(round(max(0.0, z_hi - z_lo) * st["per_m"]))
    for k in range(n_stub):
        z = z_lo + (z_hi - z_lo) * (k + rng.random()) / max(n_stub, 1)
        az = rng.random() * 2 * math.pi
        p, t, idx = trunk_at(z)
        ang = math.radians(70.0 + 25.0 * rng.random())
        d = norm(math.cos(ang) * t + math.sin(ang) * np.array([math.cos(az), math.sin(az), 0.0]))
        L = u(rng, st["length_m"])
        pts = grow(rng, p, d, L, 0.05, (-0.1, -0.1), 8.0, clip=False)
        s = tree.add(1, trunk.sid, idx, pts, "stub", rng.random())
        s.rad = np.linspace(u(rng, st["radius_m"]), 0.004, len(pts))

    # ---- level 1 scaffold
    l1 = sp["l1"]
    l1_specs = []  # (z, az, interwhorl)
    if is_spruce:
        z = max(zc0 - 0.3, sp.get("min_whorl_z_m", 0.25))
        az0 = rng.random() * 2 * math.pi
        rv = sp.get("reach_variation")  # c3a-2: natural branch-length variation (whorl x branch x broken tips)
        while z < H - 0.35:
            nb = int(rng.integers(sp["whorl_count"][0], sp["whorl_count"][1] + 1))
            wf = u(rng, rv["whorl"]) if rv else 1.0
            for b in range(nb):
                f = wf
                if rv:
                    f *= u(rng, rv["branch"])
                    if rng.random() < rv["short_p"]:
                        f *= rv["short_f"]
                l1_specs.append((z, az0 + 2 * math.pi * b / nb + rng.normal(0, 0.18), False, f))
            gap = u(rng, sp["whorl_spacing_m"]) * (0.75 + 0.35 * smoothstep(env.t(z), 0.0, 0.6) - 0.3 * smoothstep(env.t(z), 0.85, 1.0))
            n_iw = int(round(gap * sp["interwhorl_per_m"] * rng.random() * 2))
            tib = sp.get("top_interwhorl_boost", 0.0)
            if tib:  # c3a-2: fuller spire (spruce only)
                n_iw += int(round(gap * sp["interwhorl_per_m"] * tib * float(smoothstep(env.t(z), 0.65, 0.9))))
            for _ in range(n_iw):
                l1_specs.append((z + gap * (0.25 + 0.5 * rng.random()), rng.random() * 2 * math.pi, True, 1.0))
            az0 += 0.6 + rng.random()
            z += gap
    else:
        z_a, z_b = zc0 - 0.4, top - 0.25
        n1 = int(round((z_b - z_a) * l1["per_m"]))
        az0 = rng.random() * 2 * math.pi
        for k in range(n1):
            z = z_a + (z_b - z_a) * (k + 0.3 + 0.4 * rng.random()) / n1
            l1_specs.append((z, az0 + k * GOLDEN + rng.normal(0, 0.25), False, 1.0))

    l1_stems = []
    for z, az, small, vfac in l1_specs:
        host = trunk
        p, t, idx = trunk_at(z)
        if trunk2 is not None and z > fz + 0.5 and math.cos(az - faz) > 0.0:
            zz2 = trunk2.pts[:, 2]
            if z < zz2[-1]:
                i2 = float(np.interp(z, zz2, np.arange(len(zz2))))
                k2 = int(min(max(math.floor(i2), 0), len(zz2) - 2))
                f2 = i2 - k2
                p = trunk2.pts[k2] * (1 - f2) + trunk2.pts[k2 + 1] * f2
                t = norm(trunk2.pts[k2 + 1] - trunk2.pts[k2])
                idx, host = i2, trunk2
        tc = float(np.clip(env.t(z), 0.0, 1.0))
        ang = math.radians(l1["angle_deg"][1] + (l1["angle_deg"][0] - l1["angle_deg"][1]) * tc + rng.normal(0, 5.0))
        radial = np.array([math.cos(az), math.sin(az), 0.0])
        d = norm(math.cos(ang) * t + math.sin(ang) * radial)
        reach = env.radius(z, az) * u(rng, l1.get("reach", [0.82, 1.12]))
        if small:
            reach *= 0.45
        reach *= vfac
        L = reach / max(math.sin(ang), 0.35)
        if d[2] > 0.05:
            L = min(L, max(0.4, (H + 0.25 - z) / d[2]))
        L = max(L, 0.35)
        pts = grow(rng, p, d, L, l1["seg_m"], l1["tropism"], l1["wobble_deg_per_m"], env, clip=False)
        s = tree.add(1, host.sid, idx, pts, "branch", rng.random())
        l1_stems.append(s)

    # ---- voxel shade-competition grid
    vox = gen["voxel_m"]
    occupancy: dict[tuple, int] = {}

    def vkey(p):
        return (int(math.floor(p[0] / vox)), int(math.floor(p[1] / vox)), int(math.floor(p[2] / vox)))

    def spawn(parent: Stem, lv: dict, level: int, per_m_scale: float, s_range, length_fn, kind, keep_floor, cap=None):
        L = parent.length
        n = int(round(L * lv["per_m"] * per_m_scale))
        out = []
        phi0 = rng.random() * 2 * math.pi
        side = 1.0 if rng.random() < 0.5 else -1.0
        for k in range(n):
            s = s_range[0] + (s_range[1] - s_range[0]) * (k + rng.random()) / max(n, 1)
            p, t, idx = parent.sample(s)
            ang = math.radians(u(rng, lv["angle_deg"]))
            side = -side
            d = child_dir(t, ang, lv.get("mode", "spiral"), phi0 + k * GOLDEN, side, rng)
            Lc = length_fn(s, L)
            keep = keep_floor + (1.0 - keep_floor) * float(smoothstep(env.exposure(p), shade["lo"], shade["hi"]))
            r_keep = rng.random()
            if r_keep > keep or Lc < 0.06:
                continue
            if cap is not None:
                key = vkey(p + d * (Lc * 0.5))
                if occupancy.get(key, 0) >= cap:
                    continue
                occupancy[key] = occupancy.get(key, 0) + 1
            pts = grow(rng, p, d, Lc, lv["seg_m"], lv["tropism"], lv["wobble_deg_per_m"], env, flatten=lv.get("flatten", 0.0))
            if len(pts) < 2:
                continue
            out.append(tree.add(level, parent.sid, idx, pts, kind, parent.tag if level > 1 else rng.random()))
        return out

    l2, l3 = sp["l2"], sp["l3"]
    shade = sp["shade"]
    l2_stems = []
    top_boost = sp.get("top_l2_boost", 0.0)
    for b in l1_stems:
        lr = l2["length_ratio"]
        sc = 1.0 + top_boost * float(smoothstep(env.t(b.pts[0, 2]), 0.5, 0.9)) if top_boost else 1.0
        l2_stems += spawn(b, l2, 2, sc, (l2["start"], 0.96),
                          lambda s, L: (lr[0] + (lr[1] - lr[0]) * rng.random()) * L * (1.0 - 0.55 * s), "branch", shade["l2_floor"])
    l3_stems = []
    lm = l3["length_m"]
    for host, scale in [(l2_stems, 1.0), (l1_stems, 0.45 if not is_spruce else 1.0)]:
        for b in host:
            if is_spruce and b.level == 2:
                scale = 0.3
            l3_stems += spawn(b, l3, 3, scale, (l3["start"], 0.97),
                              lambda s, L: (lm[0] + (lm[1] - lm[0]) * rng.random()) * (1.0 - 0.35 * s), "twig", shade["l3_floor"],
                              cap=l3.get("voxel_cap"))

    # ---- radii (pipe model)
    # DBH is measured on the flared surface: mean flare factor at 1.3 m is 1 + amp*exp(-1.3/h)
    f13 = 1.0 + sp["flare"]["amp"] * math.exp(-1.3 / sp["flare"]["height_m"])
    _assign_radii(tree, sp, dbh / f13, H)

    # ---- foliage
    if is_spruce:
        tree.shoots = _spruce_shoots(tree, sp, env, rng, l1_stems, l2_stems, l3_stems, H)
    else:
        tree.leaves = _broadleaf_leaves(tree, sp, env, rng, l2_stems, l3_stems, sp_name)
    # foliage never below the ground plane (young crowns reach the ground); mask only, no RNG use
    for d in (tree.shoots, tree.leaves):
        if d:
            keep = d["pos"][:, 2] >= 0.08
            if not keep.all():
                for k in list(d):
                    d[k] = d[k][keep]

    tree.meta = {
        "species": sp_name, "latin": sp["latin"], "variant": vid, "generator_version": gen["version"],
        "height_target_m": H, "dbh_target_m": dbh, "crown_base_target_m": zc0, "crown_radius_target_m": R,
        "lean_deg": math.degrees(lean), "lean_az_deg": math.degrees(lean_az) % 360,
        "asymmetry": asym, "asymmetry_az_deg": math.degrees(asym_az) % 360,
        "flare": sp["flare"], "flare_phase": flare_phase, "base_sink_m": sink,
        "semantic_id": sp["semantic_id"],
        "age_class": sp.get("age_class", "mature"),
        "form": sp.get("form", "single stem"),
    }
    if trunk2 is not None:
        tree.meta["fork"] = {"z_m": round(fz, 3), "angle_deg": round(math.degrees(fang), 2), "azimuth_deg": round(math.degrees(faz) % 360, 1)}
    return tree


# --------------------------------------------------------------------------- radii


def _assign_radii(tree: Tree, sp: dict, dbh: float, H: float) -> None:
    e = sp["pipe_exponent"]
    load_base: dict[int, float] = {}
    loads: dict[int, np.ndarray] = {}
    for s in reversed(tree.stems):  # children were created after their parents
        n = len(s.pts)
        if s.kind == "stub":
            load_base[s.sid] = 0.0
            continue
        ld = np.ones(n)
        for cid in s.children:
            c = tree.stems[cid]
            k = int(math.floor(c.pidx))
            ld[: k + 1] += load_base.get(cid, 0.0)
        loads[s.sid] = ld
        load_base[s.sid] = float(ld[0])
    trunk = tree.stems[0]
    z = trunk.pts[:, 2]
    l13 = float(np.interp(1.3, z, loads[0]))
    k = (0.5 * dbh) / l13 ** (1.0 / e)
    for s in tree.stems:
        if s.kind == "stub":
            continue
        r = k * loads[s.sid] ** (1.0 / e)
        r = np.minimum.accumulate(r)  # never thicker toward the tip
        if s.sid == 0:
            frac = np.clip((z - 1.3) / max(H - 1.3, 1.0), -0.2, 1.0)
            r_lin = 0.5 * dbh * (1.0 - frac) + 0.006 * frac
            r = 0.6 * r + 0.4 * r_lin
            r = r * (0.5 * dbh) / float(np.interp(1.3, z, r))  # exact DBH at 1.3 m
        s.rad = r
    for s in tree.stems[1:]:  # a child never exceeds 80 % of its parent at the junction
        p = tree.stems[s.parent]
        rp = float(np.interp(s.pidx, np.arange(len(p.rad)), p.rad))
        s.rad = np.minimum(s.rad, 0.8 * rp)


# --------------------------------------------------------------------------- foliage


def _broadleaf_leaves(tree, sp, env, rng, l2_stems, l3_stems, species):
    """Leaf-spray cards (each card = a CC0-scan spray of 5-9 leaves on a twig) along twigs and the
    outer part of secondary branches. Records keep the leaf_* names: one record = one spray card."""
    fol = sp["foliage"]
    spacing = fol["spray_spacing_m"]
    hosts = [(s, 0.0, 1.0) for s in l3_stems] + [(s, 0.45, 1.0) for s in l2_stems]
    rec = {k: [] for k in ("pos", "dir", "nrm", "size", "rand", "tag", "crown_h", "exposure")}
    for s, s0, s1 in hosts:
        L = s.length * (s1 - s0)
        n = max(1, int(round(L / spacing)))
        phi0 = rng.random() * 2 * math.pi
        for k in range(n):
            sv = s0 + (s1 - s0) * (k + 0.5 + 0.5 * (rng.random() - 0.5)) / n
            p, t, _ = s.sample(sv)
            side = 1.0 if k % 2 else -1.0
            if species == "beech":
                # flat horizontal sprays fanning out to both sides of the twig (layered beech foliage)
                d = norm(t + perp(t) * side * math.tan(math.radians(rng.uniform(10, 45))))
                d = norm(d - UP * (0.8 * d[2]) + UP * rng.normal(-0.04, 0.10))
                nrm = norm(UP + rng.normal(0, 0.22, 3))
            else:
                # birch: sprays hang from the pendulous twigs, facing outward/up, fluttering
                phi = phi0 + k * GOLDEN
                u1 = perp(t)
                u2 = np.cross(t, u1)
                d = norm(0.6 * t + 0.45 * (math.cos(phi) * u1 + math.sin(phi) * u2) - UP * 0.55)
                out = norm(np.array([p[0], p[1], 0.0]) + UP * 0.9)
                nrm = norm(out + rng.normal(0, 0.5, 3))
            nrm = norm(nrm - np.dot(nrm, d) * d)
            rec["pos"].append(p)
            rec["dir"].append(d)
            rec["nrm"].append(nrm)
            rec["size"].append(u(rng, fol["spray_length_m"]))
            rec["rand"].append(rng.random())
            rec["tag"].append(s.tag)
            rec["crown_h"].append(float(np.clip(env.t(p[2]), 0.0, 1.0)))
            rec["exposure"].append(env.exposure(p))
    out = {k: np.asarray(v, dtype=np.float32) for k, v in rec.items()}
    sh = sp["shade"]
    keep_p = sh["leaf_floor"] + (1.0 - sh["leaf_floor"]) * smoothstep(out["exposure"], sh["lo"], sh["hi"])
    keep = rng.random(len(keep_p)) < keep_p
    out = {k: v[keep] for k, v in out.items()}
    target = fol["spray_target"]
    if len(out["rand"]) > target:
        idx = np.sort(rng.permutation(len(out["rand"]))[:target])
        out = {k: v[idx] for k, v in out.items()}
    out["atlas_idx"] = rng.integers(0, 1 << 16, len(out["rand"])).astype(np.int32)  # mod n_cards in Stage B
    return out


def _spruce_shoots(tree, sp, env, rng, l1_stems, l2_stems, l3_stems, H):
    card = sp["shoot_card_m"]
    rec = {k: [] for k in ("pos", "dir", "nrm", "length", "width", "age", "rand", "tag", "crown_h", "exposure", "hanging")}
    trunk = tree.stems[0]
    hosts = [(s, 0.0 if env.t(s.pts[0, 2]) > 0.6 else 0.15, False) for s in l1_stems]
    hosts += [(s, 0.0, False) for s in l2_stems] + [(s, 0.0, True) for s in l3_stems]
    # leader: the top of the trunk carries shoots too (c3a-2: longer leader section -> fuller spire)
    lead = sp.get("leader_shoot_m", 1.6)
    hosts.append((trunk, max(0.0, 1.0 - lead / trunk.length), True))
    for s, s0, hanging in hosts:
        a = s.arc()
        L = a[-1]
        x = s0 * L
        while x < L - 0.04:
            seg = min(card * (0.85 + 0.3 * rng.random()), L - x)
            step = seg * sp.get("shoot_overlap", 1.0)
            p0, _, _ = s.sample(x / L)
            p1, _, _ = s.sample((x + seg) / L)
            d = norm(p1 - p0)
            if hanging:
                nrm = perp(d)
                nrm = rotate(nrm, d, rng.normal(0, 0.6))
            else:
                side = perp(d)
                nrm = norm(np.cross(side, d))
                if nrm[2] < 0:
                    nrm = -nrm
                nrm = rotate(nrm, d, rng.normal(0, 0.25))
            dist_tip = L - (x + 0.5 * seg)
            e = env.exposure(0.5 * (p0 + p1))
            rec["pos"].append(0.5 * (p0 + p1))
            rec["dir"].append(d)
            rec["nrm"].append(nrm)
            rec["length"].append(seg)
            rec["width"].append(sp["shoot_width_m"] * (0.85 + 0.3 * rng.random()))
            rec["age"].append(float(np.clip(dist_tip / 1.4, 0.0, 1.0)))
            rec["rand"].append(rng.random())
            rec["tag"].append(s.tag)
            rec["crown_h"].append(float(np.clip(env.t(p0[2]), 0.0, 1.0)))
            rec["exposure"].append(e)
            rec["hanging"].append(1.0 if hanging else 0.0)
            x += step
    out = {k: np.asarray(v, dtype=np.float32) for k, v in rec.items()}
    # exposure relative to the *actual* scaffold reach per 1 m height bin (sagging branches reach less
    # far than the envelope): spruce foliage sits on the outer part of every branch, the inside is bare
    l1p = np.concatenate([b.pts for b in l1_stems])
    ax = np.array([trunk.pts[np.argmin(np.abs(trunk.pts[:, 2] - z)), :2] for z in l1p[:, 2]])
    rr = np.hypot(*(l1p[:, :2] - ax).T)
    zb = np.floor(l1p[:, 2]).astype(int)
    reach = {}
    for zi, ri in zip(zb, rr):
        reach[zi] = max(reach.get(zi, 0.0), ri)
    keys = np.array(sorted(reach))
    vals = np.array([reach[k] for k in keys])
    fz = out["pos"][:, 2]
    fax = np.array([trunk.pts[np.argmin(np.abs(trunk.pts[:, 2] - z)), :2] for z in fz])
    fr = np.hypot(*(out["pos"][:, :2] - fax).T)
    local = np.maximum(np.interp(fz, keys + 0.5, vals), 0.3)
    out["exposure"] = (fr / local).astype(np.float32)
    sh = sp["shade"]
    keep_p = sh["leaf_floor"] + (1.0 - sh["leaf_floor"]) * smoothstep(out["exposure"], sh["lo"], sh["hi"])
    keep = rng.random(len(keep_p)) < keep_p
    out = {k: v[keep] for k, v in out.items()}
    target = sp["shoot_target"]
    if len(out["rand"]) > target:
        idx = np.sort(rng.permutation(len(out["rand"]))[:target])
        out = {k: v[idx] for k, v in out.items()}
    return out
