"""Named-collection management for Saving Forest scenes.

Convention: collection names are defined here and in world.toml.
Every object in the scene belongs to exactly one of the top-level collections.
"""

from __future__ import annotations

import bpy

# Canonical ordered collection list
COLLECTIONS: list[str] = [
    "00_Terrain",
    "10_Cabin",
    "20_Trees",
    "30_Obstacles",
    "40_Vegetation_Visual",
    "50_Litter",
    "60_Backdrop",
    "65_Diorama",
    "70_Lighting",
    "80_Cameras",
    "90_Physics_Proxies",
    "99_Asset_Sources",
]


def get_or_create(name: str, parent: bpy.types.Collection | None = None) -> bpy.types.Collection:
    """Return the named collection, creating it (and linking to parent) if needed."""
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
    dest = parent if parent is not None else bpy.context.scene.collection
    if col.name not in dest.children:
        dest.children.link(col)
    return col


def link_to(obj: bpy.types.Object, col: bpy.types.Collection) -> None:
    """Move obj to col (unlink from all other collections first)."""
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def scaffold_all() -> dict[str, bpy.types.Collection]:
    """Ensure all canonical top-level collections exist.  Returns name→collection map."""
    root = bpy.context.scene.collection
    return {name: get_or_create(name, root) for name in COLLECTIONS}


def set_visibility(name: str, *, viewport: bool = True, render: bool = True) -> None:
    """Toggle viewport/render visibility of a collection by name."""
    col = bpy.data.collections.get(name)
    if col is None:
        return
    # Layer-collection visibility (viewport)
    for vlc in _iter_vlc(bpy.context.view_layer.layer_collection):
        if vlc.collection.name == name:
            vlc.hide_viewport = not viewport
            vlc.exclude = False
    col.hide_render = not render


def _iter_vlc(vlc):
    yield vlc
    for child in vlc.children:
        yield from _iter_vlc(child)
