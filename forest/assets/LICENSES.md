# Saving Forest — CC0 Asset Licenses

All downloaded assets are released under the [CC0 1.0 Universal Public Domain Dedication](https://creativecommons.org/publicdomain/zero/1.0/).
No attribution is legally required, but we record sources below as good practice.

Assets live in `forest/assets/downloads/` (gitignored).  Pinned IDs and
resolutions are in `forest/assets/asset_sources.toml`.  Re-fetch with
`uv run python scripts/fetch_assets.py --group NAME`.

---

## Poly Haven  <https://polyhaven.com>

License: CC0 1.0  
See: <https://polyhaven.com/license>

### Ground and sky: Terrain textures

| Slug | Type | Resolution | Author | Use |
|---|---|---|---|---|
| forest_floor | texture | 2k | Rob Tuytel | Ground base |
| forest_leaves_02 | texture | 2k | Rob Tuytel | Leaf-litter layer 1 |
| leaves_forest_ground | texture | 2k | Rob Tuytel | Leaf-litter layer 2 |
| brown_mud_leaves_01 | texture | 2k | Rob Tuytel | Trail shoulder dirt |
| forrest_ground_01 | texture | 2k | Joost Vanhoutte | Moss/moisture zone |
| gravel_floor | texture | 2k | Rob Tuytel | Trail core gravel |
| leaf_scattered_gravel | texture | 2k | Rob Tuytel | Gravel/leaf blend |
| stony_dirt_path | texture | 2k | Rob Tuytel | Trail tread fallback |
| excavated_soil_wall | texture | 2k | Rob Tuytel | Diorama soil-cut skirt |

The displacement (height) map `*_disp_2k.png` of each of the nine ground textures was added (same CC0
assets, one more map each). Height maps are used for visual bump detail and height-based layer blending
only, never to displace geometry. Physical tile sizes are pinned as `size_m` in `asset_sources.toml`.

### Ground and sky: HDRIs

| Slug | Resolution | Author | Use |
|---|---|---|---|
| kloofendal_48d_partly_cloudy_puresky | 4k | Greg Zaal | Sunny late-morning sky |
| kloofendal_misty_morning_puresky | 4k | Greg Zaal | Misty morning hero preset |

### Ground and sky: Derived HDRI (modified copy; the original is unchanged)

| Derived file | Source | Modification | Record |
|---|---|---|---|
| `downloads/derived/kloofendal_48d_partly_cloudy_puresky_nosun_4k.hdr` | kloofendal_48d_partly_cloudy_puresky (4k, CC0, Greg Zaal) | Pixels within 3° of the sun replaced by the mean of the 3–4.5° sky annulus; the removed energy drives one matched sun lamp | `forest/assets/derived_hdri.json` (source + derived SHA-256, sun direction/strength), produced by `forest/blender/derive_hdri.py` |

CC0 permits modification; the derived file is reproducible and gitignored like all downloads.

### Trees: Bark textures

| Slug | Type | Resolution | Author | Physical tile | Use |
|---|---|---|---|---|---|
| chinese_hackberry_bark | texture | 2k | Charlotte Baglioni | 1.8 m | Beech bark (desaturated toward smooth silver-grey) |
| pine_bark | texture | 2k | Dimitrios Savva | 2.0 m (used at 1.1 m) | Spruce bark (tinted reddish-grey, finer plates) |

### Forest floor: Rock, log and stump models

All CC0 (Poly Haven). Each file is the 2k `.blend` plus its referenced textures (diffuse JPG, OpenGL normal EXR,
roughness JPG/EXR) under `forest/assets/downloads/poly_haven/<slug>/` (gitignored, unmodified; SHA-256 in
`asset_checksums.json`). Authors were taken from the Poly Haven API at fetch time: four pins had the wrong author, and
they are corrected in `asset_sources.toml`.

| Slug | Type | Resolution | Author (Poly Haven API) | Use |
|---|---|---|---|---|
| rock_moss_set_01 | model | 2k | Kless Gyzen (pin said Rob Tuytel) | Rock set: 6 rocks of 2.1–3.4 m, scaled per instance (pin said "small") |
| rock_moss_set_02 | model | 2k | Kless Gyzen (pin said Rob Tuytel) | Rock set: 7 rocks of 1.0–2.5 m |
| boulder_01 | model | 2k | Rico Cilliers (pin said Jakub Javůrek) | Boulder (LOD0 used) |
| dead_tree_trunk | model | 2k | Rob Tuytel | Fallen log, 3.05 m |
| dead_tree_trunk_02 | model | 2k | Jenelle van Heerden (photography), Rico Cilliers (processing) (pin said Rob Tuytel) | Fallen log with stubs, 4.05 m (LOD0 used) |
| tree_stump_01 | model | 2k | Rob Tuytel | Tree stump |
| tree_stump_02 | model | 2k | Rob Tuytel | Tree stump |

**Processed versions.** These are kept separate from the originals.
- `forest/assets/library/obstacles.blend` is built by `forest/blender/build_obstacle_library.py`. It
  holds 18 variants, each in its own `SRC_<CLASS>_<id>` collection, made from mesh objects appended from the
  originals. Nothing else is appended: no text blocks, worlds or scripts.
- Each processed mesh has its object transform baked in and its XY recentred.
- The textures are the original files, referenced by relative path. They are not copied or modified.
- Per-variant records are in `forest/assets/obstacle_catalog.json`: source SHA-256, processing, dimensions,
  ground-contact outline, footprint and collision proxy.
- The original rock-set `.blend` files contain an embedded text block, `blender_gltf_script_Models.py`, and a
  dangling HDRI reference. They are never executed or carried over: Blender runs with `--disable-autoexec`, and only
  mesh objects are appended.

---

## ambientCG  <https://ambientcg.com>

License: CC0 1.0  
See: <https://ambientcg.com/license>

### Trees: Bark and leaf atlases

| ID | Type | Resolution | Use | Status after inspection |
|---|---|---|---|---|
| Bark001 | texture | 2K-JPG | Birch black fissured lower trunk | used |
| Bark005 | texture | 2K-JPG | Beech bark alternative | downloaded, not used (chinese_hackberry_bark chosen) |
| Bark014 | texture | 2K-JPG | Spruce bark alternative | downloaded, not used (pine_bark chosen) |
| LeafSet006 | atlas | 2K-JPG | Birch leaves (pointed, serrate) — composited into the birch spray atlas | used |
| LeafSet024 | atlas | 2K-JPG | Beech leaves (oval, parallel veins) — composited into the beech spray atlas | used |
| LeafSet004 | atlas | 2K-JPG | Birch leaf candidate | downloaded, not used (turned out to be lilac/cordate) |
| LeafSet007 | atlas | 2K-JPG | Autumn yellow reference | downloaded; used only as the visual reference for the shader's autumn colours |
| LeafSet019 | atlas | 2K-JPG | Conifer sprig fallback | downloaded, not used (flat fir/cedar frond; spruce uses the procedural atlas) |

### Cabin: Cabin textures and interior props (all Poly Haven)

| Slug | Type | Resolution | Author (Poly Haven API) | Use |
|---|---|---|---|---|
| wood_trunk_wall | texture | 2k | Amal Kumar | Cabin log faces |
| roof_slates_02 | texture | 2k | Rob Tuytel | Roof slates |
| rustic_stone_wall | texture | 2k | Dimitrios Savva | Stone footing, chimney, fireplace |
| old_wood_floor | texture | 2k | Guillaume Monsergent | Interior plank floor |
| wood_floor_deck | texture | 2k | Dimitrios Savva | Porch deck, steps, ramp |
| raw_plank_wall | texture | 2k | Dimitrios Savva | Annex walls, gables, doors, fascia |
| ArmChair_01 | model | 2k | Kirill Sannikov | Armchairs |
| Sofa_01 | model | 2k | Kirill Sannikov | Sofa |
| Rockingchair_01 | model | 2k | Jorge Camacho | Rocking chair |
| WoodenTable_01 | model | 2k | Ethan Place | Dining table |
| Shelf_01 | model | 2k | Gabriel Radić | Bookshelf |
| Lantern_01 | model | 2k | Rajil Jose Macatangay | Porch and annex lanterns |
| vintage_oil_lamp | model | 2k | Monsta3D | Table lamp |
| potted_plant_01 | model | 2k | Rico Cilliers | Interior plant |
| book_encyclopedia_set_01 | model | 2k | John Malcolm | Books |
| hatchet | model | 2k | James Ray Cock, Ulan Cabanilla | Hatchet in the porch chopping block |

Everything else in the cabin is procedural: log geometry, chinking, windows, doors, railings, chimney, fireplace, rug,
cat bed, scratching post, sorting bins, docking pad, chute, tool rack, bed and kitchenette.

SHA-256 and byte size of every downloaded file: `forest/assets/asset_checksums.json` (written by
`scripts/fetch_assets.py`). Author field for ambientCG assets: ambientCG (the API does not list an author).

### Trees: Derived and procedural tree textures

| File (forest/assets/library/textures/) | Derived from | Record |
|---|---|---|
| `birch_spray_atlas_{color,opacity,normal,leafid}.png` | LeafSet006 (CC0) leaf scans composited on procedural twigs | `forest/assets/derived_trees.json` |
| `beech_spray_atlas_{color,opacity,normal,leafid}.png` | LeafSet024 (CC0) leaf scans composited on procedural twigs | `forest/assets/derived_trees.json` |
| `spruce_shoot_atlas_{color,opacity}.png` | procedural (no external source) | `forest/assets/derived_trees.json` |
| `impostors/<variant>_impostor.png` | orthographic Cycles bakes of each variant's LOD1 (built only from the CC0 and procedural inputs above) | `forest/assets/derived_trees.json` |

Derived files record source paths, source SHA-256 and output SHA-256; they are reproducible with
`uv run python scripts/build_tree_atlases.py`. Card geometry (UV polygons) is derived data in
`forest/exports/trees/atlases/*.json`.
