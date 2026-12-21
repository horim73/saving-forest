"""Render-time lighting / exposure / atmosphere profiles (isolated, reversible, opt-in).

A profile is a TOML file (the one used for the pictures is forest/config/lighting.toml). render_forest.py applies it with
--lighting-profile <path> AFTER the base scene preset (common/lighting.py) and setup_cycles(); without the flag every render is
exactly the default look. Nothing is saved to the world .blend.

Keys (all optional):
    [cycles]            max_bounces, diffuse_bounces, glossy_bounces, transmission_bounces, volume_bounces
    [<preset>.view]     exposure, look
    [<preset>.world]    light_strength (sky for light rays), camera_strength (sky seen by the camera)
    [<preset>.sun]      strength_scale
    [<preset>.haze]     fog_density, fog_color
    [shell]             interior_tone (front-wall tone factor of SF_TreelineShell; backdrop value 0.3)
"""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

import bpy


def load(path: str | Path | None) -> dict | None:
    if not path:
        return None
    p = Path(path)
    d = tomllib.loads(p.read_text())
    d["_path"] = str(p)
    d["_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return d


def apply_cycles(scene, prof: dict | None) -> dict:
    if not prof or "cycles" not in prof:
        return {}
    for k, v in prof["cycles"].items():
        setattr(scene.cycles, k, int(v))
    return {k: getattr(scene.cycles, k) for k in prof["cycles"]}


def apply_preset(scene, preset: str, prof: dict | None) -> dict:
    """Apply the per-preset parts (call after setup_lighting for that preset)."""
    out: dict = {}
    if not prof:
        return out
    pc = prof.get(preset, {})
    v = pc.get("view", {})
    if "exposure" in v:
        scene.view_settings.exposure = float(v["exposure"])
    if "look" in v:
        scene.view_settings.look = v["look"]
    out["view"] = {"exposure": scene.view_settings.exposure, "look": scene.view_settings.look,
                   "view_transform": scene.view_settings.view_transform}
    w = pc.get("world", {})
    if w:
        nt = scene.world.node_tree
        mix = next(n for n in nt.nodes if n.type == "MIX_SHADER")
        bg_light = mix.inputs[1].links[0].from_node
        bg_cam = mix.inputs[2].links[0].from_node
        if "light_strength" in w:
            bg_light.inputs["Strength"].default_value = float(w["light_strength"])
        if "camera_strength" in w:
            bg_cam.inputs["Strength"].default_value = float(w["camera_strength"])
        out["world"] = {"light_strength": bg_light.inputs["Strength"].default_value,
                        "camera_strength": bg_cam.inputs["Strength"].default_value}
    s = pc.get("sun", {})
    if s:
        suns = [o for o in bpy.data.objects if o.type == "LIGHT" and o.data.type == "SUN"]
        for o in suns:
            o.data.energy *= float(s.get("strength_scale", 1.0))
        out["sun"] = {"strength": [o.data.energy for o in suns]}
    h = pc.get("haze", {})
    if h:
        mat = bpy.data.materials.get("SF_Atmosphere")
        vol = next(n for n in mat.node_tree.nodes if n.type == "PRINCIPLED_VOLUME")
        vol.inputs["Density"].default_value = float(h["fog_density"])
        vol.inputs["Color"].default_value = (*h["fog_color"], 1.0)
        out["haze"] = {"fog_density": float(h["fog_density"]), "fog_color": list(h["fog_color"])}
    sh = prof.get("shell", {})
    if "interior_tone" in sh and (mat := bpy.data.materials.get("SF_TreelineShell")) is not None:
        for n in mat.node_tree.nodes:
            if n.type == "MAP_RANGE" and abs(n.inputs["To Max"].default_value - 0.3) < 1e-6 and abs(n.inputs["To Min"].default_value - 1.0) < 1e-6:
                n.inputs["To Max"].default_value = float(sh["interior_tone"])
                out["shell_interior_tone"] = float(sh["interior_tone"])
    return out
