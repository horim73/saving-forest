"""Saving Forest world generation (Milestone 1).

Pure numpy + stdlib so the same code runs inside Blender's bundled Python and in the
project venv (MuJoCo side). Pillow-dependent visualisation lives in ``viz`` and must not be
imported from Blender.

Conventions: meters, Z up, +X east, +Y north, origin = cabin center,
z = 0 is the lowest terrain point, ``H[i, j]`` with row i south->north and column j west->east,
grid cells split along the SW->NE diagonal (MuJoCo hfield triangulation).
"""

GENERATOR_VERSION = "0.1.0"
