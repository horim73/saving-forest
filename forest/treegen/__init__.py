"""Saving Forest procedural tree generator.

Trees are made in two stages. Stage A is this package: it grows the skeletons and fits the solid shapes. Stage B is
forest/blender/build_tree_library.py: it turns the skeletons into meshes.

Pure numpy + stdlib (importable inside Blender 5.3). Produces deterministic tree skeletons
(stems with radii), foliage attachment records (leaf cards / spruce shoot cards), measured
dimensions, collider metadata for MuJoCo and robot-obstruction records.

Modules:
    params    — load forest/config/trees.toml
    rng       — seeded PCG64 generators (sha256 of species/variant/version)
    vec       — small vector helpers
    growth    — species-driven recursive growth with envelope and shade competition
    trunk     — shared trunk surface model (radius profile + root flare), used by Stage A and B
    colliders — capsule-chain fit, containment metrics, obstruction / soft-obstacle records
    catalog   — measurement, hashing and output writing
    atlas     — leaf-atlas analysis and the spruce needle-shoot atlas (needs Pillow; uv only)
"""

GENERATOR_VERSION = "c3a-1"  # goes into the random seed: another value grows other trees
