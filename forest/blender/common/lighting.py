"""Lighting for Saving Forest.

Presets
    sunny  Scene light = sun-less copy of kloofendal_48d_partly_cloudy_puresky (strength 1, linear)
           + ONE sun lamp whose direction / irradiance / colour were measured from that HDRI's sun
           (forest/assets/derived_hdri.json, forest/blender/derive_hdri.py).
           Camera-visible sky = the ORIGINAL HDRI (clouds and sun disc unchanged).
    misty  Scene light = original kloofendal_misty_morning_puresky (near-uniform, peak luminance 1.7)
           + a low warm sun lamp on the HDRI's bright side + a bounded homogeneous fog volume.

Atmosphere
    A closed box (SF_Atmosphere, 70_Lighting) with a homogeneous Principled Volume. A *world* volume
    is not used: it attenuates the infinitely distant background and blacks out the sky. Homogeneous density keeps Cycles on fast distance sampling.

View modes
    "ground"  sky visible to the camera, atmosphere on.
    "studio"  neutral grey gradient for camera rays (diorama / map views, like reference 3),
              atmosphere off; scene lighting unchanged.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import bpy
from mathutils import Vector

REPO = Path(__file__).resolve().parents[3]
DOWNLOADS = REPO / "forest" / "assets" / "downloads"
DERIVED_RECORD = REPO / "forest" / "assets" / "derived_hdri.json"
SUNNY_SLUG = "kloofendal_48d_partly_cloudy_puresky"
MISTY_SLUG = "kloofendal_misty_morning_puresky"

# Tuned by visual inspection of the base scene previews.
PRESETS = {
    "sunny": {
        "exposure": 0.3,
        "look": "AgX - Medium High Contrast",
        "sky_strength": 1.0,
        "fog_density": 0.0011,
        "fog_top_m": 45.0,
        "fog_color": (0.78, 0.86, 1.0),
        "fog_anisotropy": 0.35,
    },
    "misty": {
        "exposure": 0.15,
        "look": "AgX - Base Contrast",
        "sky_strength": 0.55,
        "sun_elevation_deg": 13.0,
        "sun_azimuth_deg_ccw_from_east": -43.0,  # bright side of the misty HDRI
        "sun_strength": 5.0,
        "sun_color": (1.0, 0.80, 0.58),
        "fog_density": 0.012,
        "fog_top_m": 14.0,  # shallow ground fog: the low sun reaches it from above
        "fog_color": (1.0, 0.95, 0.88),
        "fog_anisotropy": 0.7,
    },
}
ATMOSPHERE_RADIUS = 390.0  # cylinder enclosing the whole backdrop (corner of the 270 m square = 382 m)
ATMOSPHERE_ZMIN = -4.0     # top per preset: fog_top_m
ATMOSPHERE_SIDES = 64      # a cylinder: a box shows bright vertical 'columns' at its corners


def _node(nt, type_: str, loc=(0, 0)):
    n = nt.nodes.new(type_)
    n.location = loc
    return n


def _hdri(slug: str) -> Path | None:
    d = DOWNLOADS / "poly_haven" / slug
    if not d.is_dir():
        return None
    return next((p for p in sorted(d.iterdir()) if p.suffix.lower() in (".hdr", ".exr")), None)


def derived_record() -> dict:
    return json.loads(DERIVED_RECORD.read_text())[SUNNY_SLUG]


def _load_linear(path: Path):
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = "Linear Rec.709"
    return img


def _set_look(scene, preset: str):
    cfg = PRESETS[preset]
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = cfg["exposure"]
    scene.view_settings.gamma = 1.0
    for look in (cfg["look"], "AgX - Medium High Contrast", "None"):
        try:
            scene.view_settings.look = look
            break
        except TypeError:
            continue


def _build_world(preset: str):
    """World = mix(light rays: lighting HDRI, camera rays: mix(visible HDRI, studio gradient))."""
    name = f"SF_World_{preset.capitalize()}"
    world = bpy.data.worlds.get(name) or bpy.data.worlds.new(name)
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    cfg = PRESETS[preset]
    out = _node(nt, "ShaderNodeOutputWorld", (1400, 0))
    mix = _node(nt, "ShaderNodeMixShader", (1200, 0))
    path = _node(nt, "ShaderNodeLightPath", (900, 300))
    bg_light = _node(nt, "ShaderNodeBackground", (900, 100))
    bg_cam = _node(nt, "ShaderNodeBackground", (900, -150))
    nt.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(bg_light.outputs[0], mix.inputs[1])
    nt.links.new(bg_cam.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])

    if preset == "sunny":
        light_path = REPO / derived_record()["derived"]
        cam_path = _hdri(SUNNY_SLUG)
    else:
        light_path = cam_path = _hdri(MISTY_SLUG)
    env_l = _node(nt, "ShaderNodeTexEnvironment", (500, 100))
    env_l.image = _load_linear(light_path)
    env_c = _node(nt, "ShaderNodeTexEnvironment", (300, -150))
    env_c.image = _load_linear(cam_path)
    nt.links.new(env_l.outputs["Color"], bg_light.inputs["Color"])
    bg_light.inputs["Strength"].default_value = cfg["sky_strength"]

    # studio gradient for camera rays (switched per view via the SF_Studio value node)
    grad_coord = _node(nt, "ShaderNodeTexCoord", (-100, -450))
    sep = _node(nt, "ShaderNodeSeparateXYZ", (100, -450))
    ramp = _node(nt, "ShaderNodeMapRange", (300, -450))
    ramp.inputs["From Min"].default_value = -0.2
    ramp.inputs["From Max"].default_value = 0.8
    ramp.inputs["To Min"].default_value = 0.10
    ramp.inputs["To Max"].default_value = 0.30
    nt.links.new(grad_coord.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Value"])
    studio_toggle = _node(nt, "ShaderNodeValue", (300, -650))
    studio_toggle.name = "SF_Studio"
    studio_toggle.outputs[0].default_value = 0.0
    sel = _node(nt, "ShaderNodeMix", (650, -250))
    sel.data_type = "RGBA"
    nt.links.new(studio_toggle.outputs[0], sel.inputs["Factor"])
    nt.links.new(env_c.outputs["Color"], sel.inputs["A"])
    nt.links.new(ramp.outputs["Result"], sel.inputs["B"])
    nt.links.new(sel.outputs["Result"], bg_cam.inputs["Color"])
    bg_cam.inputs["Strength"].default_value = cfg["sky_strength"]
    return world, light_path, cam_path


def _sun(col, preset: str):
    for o in list(col.objects):
        if o.type == "LIGHT" and o.data.type == "SUN":
            bpy.data.objects.remove(o, do_unlink=True)
    lamp = bpy.data.lights.new(f"Sun_{preset.capitalize()}", "SUN")
    if preset == "sunny":
        rec = derived_record()
        d = Vector(rec["sun_direction_world"])
        lamp.energy = rec["sun_irradiance_strength"]
        lamp.color = rec["sun_color_linear"]
        elev, az = rec["sun_elevation_deg"], rec["sun_azimuth_deg_ccw_from_east"]
    else:
        cfg = PRESETS[preset]
        elev, az = cfg["sun_elevation_deg"], cfg["sun_azimuth_deg_ccw_from_east"]
        e, a = math.radians(elev), math.radians(az)
        d = Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
        lamp.energy = cfg["sun_strength"]
        lamp.color = cfg["sun_color"]
    lamp.angle = math.radians(0.53)  # real solar disc: crisp (later dappled) shadows
    obj = bpy.data.objects.new(lamp.name, lamp)
    obj.rotation_euler = d.to_track_quat("Z", "Y").to_euler()  # lamp shines along its -Z
    col.objects.link(obj)
    return obj, {"elevation_deg": elev, "azimuth_deg_ccw_from_east": az, "strength": lamp.energy, "direction_to_sun": list(d)}


def _atmosphere(col, preset: str):
    # exactly one atmosphere object: remove every previous one (object and mesh) before rebuilding
    for o in [o for o in bpy.data.objects if o.name.startswith("SF_Atmosphere")]:
        data = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if data is not None and data.users == 0:
            bpy.data.meshes.remove(data)
    import numpy as np

    z0, z1 = ATMOSPHERE_ZMIN, PRESETS[preset]["fog_top_m"]
    k = ATMOSPHERE_SIDES
    ang = np.linspace(0, 2 * np.pi, k, endpoint=False)
    ring = [(ATMOSPHERE_RADIUS * np.cos(a), ATMOSPHERE_RADIUS * np.sin(a)) for a in ang]
    verts = [(x, y, z0) for x, y in ring] + [(x, y, z1) for x, y in ring]
    faces = [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)]  # walls, outward
    faces.append(tuple(range(k - 1, -1, -1)))  # bottom, facing down
    faces.append(tuple(range(k, 2 * k)))  # top, facing up
    mesh = bpy.data.meshes.new("SF_Atmosphere")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("SF_Atmosphere", mesh)
    obj["sf_class"] = "atmosphere"
    obj["sf_physics"] = "none"
    col.objects.link(obj)
    mat = bpy.data.materials.get("SF_Atmosphere") or bpy.data.materials.new("SF_Atmosphere")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = _node(nt, "ShaderNodeOutputMaterial", (400, 0))
    vol = _node(nt, "ShaderNodeVolumePrincipled", (100, 0))
    cfg = PRESETS[preset]
    vol.inputs["Density"].default_value = cfg["fog_density"]
    vol.inputs["Color"].default_value = (*cfg["fog_color"], 1.0)
    vol.inputs["Anisotropy"].default_value = cfg["fog_anisotropy"]
    nt.links.new(vol.outputs[0], out.inputs["Volume"])
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def setup_lighting(preset: str = "sunny", scene=None) -> dict:
    if preset not in PRESETS:
        raise ValueError(f"Unknown lighting preset {preset!r}")
    scene = scene or bpy.context.scene
    col = bpy.data.collections.get("70_Lighting")
    if col is None:
        col = bpy.data.collections.new("70_Lighting")
        scene.collection.children.link(col)
    world, light_path, cam_path = _build_world(preset)
    scene.world = world
    _, sun = _sun(col, preset)
    _atmosphere(col, preset)
    _set_look(scene, preset)
    return {
        "preset": preset,
        "hdri_lighting": str(Path(light_path).relative_to(REPO)),
        "hdri_camera": str(Path(cam_path).relative_to(REPO)),
        "hdri_colorspace": "Linear Rec.709",
        "sun": sun,
        "exposure": PRESETS[preset]["exposure"],
        "look": scene.view_settings.look,
        "fog_density": PRESETS[preset]["fog_density"],
    }


def set_view_mode(scene, mode: str) -> None:
    """'ground' = visible sky + atmosphere; 'studio' = grey gradient background, no atmosphere."""
    studio = mode == "studio"
    node = scene.world.node_tree.nodes.get("SF_Studio")
    node.outputs[0].default_value = 1.0 if studio else 0.0
    atm = bpy.data.objects.get("SF_Atmosphere")
    if atm is not None:
        atm.hide_render = studio


def setup_cycles(scene=None, quality: str = "preview") -> None:
    scene = scene or bpy.context.scene
    if quality == "interactive":
        scene.render.engine = "BLENDER_EEVEE"
        scene.render.resolution_x, scene.render.resolution_y = 960, 540
        return
    scene.render.engine = "CYCLES"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = True
        scene.cycles.device = "GPU"
    except Exception as exc:  # pragma: no cover
        print(f"  [cycles] Metal unavailable, CPU render: {exc}")
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = True
    scene.cycles.samples = {"draft": 32, "preview": 128, "cinematic": 512}.get(quality, 128)
    scene.cycles.adaptive_threshold = {"draft": 0.05, "preview": 0.02, "cinematic": 0.012}.get(quality, 0.02)
    if quality == "cinematic":
        scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    else:
        scene.render.resolution_x, scene.render.resolution_y = 960, 540
    scene.render.resolution_percentage = 100
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 4
    scene.cycles.volume_bounces = 1
    scene.cycles.transparent_max_bounces = 16
    scene.render.film_transparent = False
