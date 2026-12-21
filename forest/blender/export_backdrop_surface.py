"""Export the visual-only Backdrop_Ring surface (vertices, triangles) for numpy placement of edge vegetation.

    "$BLENDER" -b --factory-startup --python forest/blender/export_backdrop_surface.py

Reads forest/blender/saving_forest_world.blend (read-only; nothing is saved) and writes
forest/exports/backdrop/backdrop_ring_mesh.npz (float32 vertices, int32 triangles) + a SHA-256 record.
"""

import hashlib
import json
from pathlib import Path

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "forest" / "exports" / "backdrop"
bpy.ops.wm.open_mainfile(filepath=str(REPO / "forest" / "blender" / "saving_forest_world.blend"))
o = bpy.data.objects["Backdrop_Ring"]
me = o.data
me.calc_loop_triangles()
V = np.zeros(len(me.vertices) * 3, dtype=np.float32)
me.vertices.foreach_get("co", V)
V = (np.array(o.matrix_world)[:3, :3] @ V.reshape(-1, 3).T).T + np.array(o.matrix_world)[:3, 3]
T = np.zeros(len(me.loop_triangles) * 3, dtype=np.int32)
me.loop_triangles.foreach_get("vertices", T)
OUT.mkdir(parents=True, exist_ok=True)
p = OUT / "backdrop_ring_mesh.npz"
np.savez(p, vertices=V.astype(np.float32), triangles=T.reshape(-1, 3))
rec = {"vertices": int(len(V)), "triangles": int(len(T) // 3), "sha256_vertices": hashlib.sha256(V.astype(np.float32).tobytes()).hexdigest(),
       "sha256_triangles": hashlib.sha256(T.tobytes()).hexdigest(), "source": "saving_forest_world.blend:Backdrop_Ring (base-scene, unchanged)"}
(OUT / "backdrop_ring_mesh.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
print("BACKDROP_EXPORT", rec)
