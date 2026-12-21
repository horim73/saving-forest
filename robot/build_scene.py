"""Put the robot, the dump station and the cans into the forest.

The forest comes from physics/exports/world (100 m x 100 m of ground, 482 trees, logs, stumps, rocks and the cabin). Every solid of it
is kept. Its own litter is left out; the cans come from a layout file instead (deciding/layouts).
"""

import copy
import json
import math
import re
import xml.etree.ElementTree as ET

import mujoco

from robot.paths import ROBOT_MODEL, SCENE_BASE, WORLD_HEIGHTS, WORLD_XML
from walking.forest_map import HOME_XY, z_at

STATION_CENTRE = (-0.0545, 0.51)  # relative to the first dock
FIXED_PADS = ("fixed_pad_1", "fixed_pad_2")  # the two flat pads of the gripper half that does not move
CONTACT_ACCURACY = 1e-10  # the default, 1e-6, lets some contacts between two meshes come out with the wrong direction


def station_z():
    """Height of the ground under the station."""
    return z_at(HOME_XY[0] + STATION_CENTRE[0], HOME_XY[1] + STATION_CENTRE[1])


def _group(name):
    """TREE_birch_v01_0132_c4 -> TREE_birch_v01_0132: the parts of one tree stay together."""
    return "CABIN" if name.startswith("COL_CABIN") else re.sub(r"_c\d+$", "", name)


def _solids(world):
    """Everything in the forest that does not move, sorted by name, and the meshes that belong to it."""
    solids = [g for g in world.find("worldbody").findall("geom") if g.get("name") != "terrain"]
    solids.sort(key=lambda g: ("BOUNDARY_" if g.get("name").startswith("BOUNDARY") else "") + _group(g.get("name")))
    used = {g.get("mesh") for g in solids if g.get("mesh")}
    meshes = sorted((a for a in world.find("asset").findall("mesh") if a.get("name") in used), key=lambda a: a.get("name"))
    return solids, meshes


def scene_xml(cans):
    """cans: list of dict(name, pos, quat). -> MJCF text that refers to files by absolute path."""
    root, world = ET.parse(SCENE_BASE).getroot(), ET.parse(WORLD_XML).getroot()
    root.find("include").set("file", str(ROBOT_MODEL))
    solids, meshes = _solids(world)
    heights = world.find("asset/hfield[@name='terrain']")
    heights.set("file", str(WORLD_HEIGHTS))
    root.find("asset").extend([heights, *meshes])
    body = root.find("worldbody")
    ground = world.find("worldbody/geom[@name='terrain']")
    body[1:1] = [ground, *solids]
    for g in body.findall("geom"):
        if g.get("name").startswith("station_"):
            x, y, z = (float(v) for v in g.get("pos").split())
            g.set("pos", f"{x + HOME_XY[0]:.6f} {y + HOME_XY[1]:.6f} {z + station_z():.6f}")
    template = body.find("body[@name='can']")
    body.remove(template)
    for can in cans:
        b = copy.deepcopy(template)
        for e in b.iter():
            if e.get("name"):
                e.set("name", e.get("name").replace("can", can["name"], 1))
        b.set("pos", " ".join(f"{v:.6f}" for v in can["pos"]))
        b.set("quat", " ".join(f"{v:.12g}" for v in can["quat"]))
        body.append(b)
    return ET.tostring(root, encoding="unicode")


def _soften_fixed_pads(spec):
    """The can touches the flat pads of the gripper with a softer contact than everything else, like a rubber pad."""
    flat = [
        g
        for g in spec.body("link06").geoms
        if g.type == mujoco.mjtGeom.mjGEOM_BOX and abs(g.size[0] - 0.014) < 1e-9 and abs(g.size[2] - 0.004) < 1e-9
    ]
    for g, name in zip(sorted(flat, key=lambda g: g.pos[1]), FIXED_PADS, strict=True):
        g.name = name
    for can in sorted(g.name for g in spec.geoms if g.name.startswith("can_") and g.name.endswith("_geom")):
        for pad in FIXED_PADS:
            p = spec.add_pair()
            p.geomname1, p.geomname2, p.name = pad, can, f"{pad}_{can}"
            p.condim, p.friction = 6, [0.6, 0.6, 0.005, 0.005, 0.005]
            p.solref, p.solimp, p.margin, p.gap = [0.02, 1.0], [0.75, 0.95, 0.002, 0.5, 2.0], 0.0, 0.0


def build_scene(layout) -> mujoco.MjModel:
    """layout: path of a layout file."""
    spec = mujoco.MjSpec.from_string(scene_xml(json.loads(layout.read_text())["cans"]))
    _soften_fixed_pads(spec)
    model = spec.compile()
    model.opt.ccd_tolerance = CONTACT_ACCURACY
    return model


def start_data(model, dock) -> mujoco.MjData:
    """The robot stands at a dock (x, y, heading), legs and arm in their home position."""
    data = mujoco.MjData(model)
    home = model.key("home")
    mujoco.mj_resetDataKeyframe(model, data, home.id)
    data.qvel[:] = 0
    x, y, heading = dock
    data.qpos[:7] = [x, y, float(home.qpos[2]) + z_at(x, y), math.cos(heading / 2), 0, 0, math.sin(heading / 2)]
    return data
