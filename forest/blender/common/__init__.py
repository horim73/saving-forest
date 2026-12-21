"""sf — Saving Forest Blender helpers.

Importable from inside Blender scripts by inserting REPO/forest/blender at
the front of sys.path.  All modules use only stdlib + numpy + bpy (no Pillow).

Sub-modules:
    collections  — named-collection management (get_or_create, link_to)
    terrain      — terrain mesh rebuild + semantic attribute baking for base-scene
    materials    — PBR material builders driven by downloaded CC0 textures
    lighting     — HDRI + sun lamp setup for the two presets
    cameras      — named camera setup for all step presets
    trees        — tree library tree meshing (wood tubes with flare, leaf-spray cards, spruce spray cards)
    tree_materials — tree library bark and foliage materials (season control is render-only)
"""
