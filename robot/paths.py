"""Where things are: every file the mission code reads is named here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# robot
BINWALKER = ROOT / "robot/third_party/binwalker"
ROBOT_MODEL = ROOT / "robot/models/robot_with_bin.xml"  # AlienGo + Z1 + tilting bin
SCENE_BASE = ROOT / "robot/models/scene_base.xml"  # light, dump station, one can
BIN = ROOT / "robot/config/bin.json"
GAIT = ROOT / "walking/models/tuned_gait.npz"

# forest (generated; see scripts/export_physics_world.py)
WORLD_XML = ROOT / "physics/exports/world/forest_world.xml"
WORLD_HEIGHTS = ROOT / "physics/exports/world/terrain_hfield_x4.bin"
TRAILS = ROOT / "forest/exports/layout/trails.json"

# maps and tables
ZONES = ROOT / "walking/maps/zones.json"
TERRAIN_KEEPOUTS = ROOT / "walking/maps/terrain_keepouts.json"
ROOT_KEEPOUTS = ROOT / "walking/maps/root_keepouts.json"
GRASP_ENVELOPE = ROOT / "grasping/tables/grasp_envelope.json"
STANCE_MODEL = ROOT / "grasping/tables/stance_model.json"
PLACEMENTS = ROOT / "grasping/tables/placements.json"

# decisions
MISSION = ROOT / "deciding/config/mission.json"
GRAPH = ROOT / "deciding/graph"
LAYOUTS = ROOT / "deciding/layouts"
