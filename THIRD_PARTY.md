# Third-party material

The code in this repository is under the [MIT License](LICENSE). The docs and pictures are under [CC BY 4.0](LICENSE-docs). The parts below belong to others and keep their own licenses.

## In this repository

| What | Where | Source | License |
|---|---|---|---|
| Robot model, bin, walking policy and its wrapper | [`robot/third_party/binwalker/`](robot/third_party/binwalker/) | [BinWalker](https://github.com/iit-DLSLab/trash-collection-isaaclab), commit `76c51c4`, © 2025 DLS Lab, Istituto Italiano di Tecnologia | [BSD-3-Clause](robot/third_party/binwalker/LICENSE) |
| Unitree AlienGo body meshes | [`robot/third_party/binwalker/aliengo/`](robot/third_party/binwalker/aliengo/) | Unitree Robotics, [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco/tree/f3300ff1bf0ab9efbea0162717353480d9b05d73/data/aliengo/meshes) commit `f3300ff`, through BinWalker | [BSD-3-Clause](robot/third_party/binwalker/aliengo/LICENSE) |
| Unitree Z1 arm meshes | [`robot/third_party/binwalker/z1/`](robot/third_party/binwalker/z1/) | Unitree Robotics, as published in [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_z1), through BinWalker | [BSD-3-Clause](robot/third_party/binwalker/z1/LICENSE) |
| Robot description | [`robot/models/robot_with_bin.xml`](robot/models/robot_with_bin.xml) | based on BinWalker's model files, changed | BSD-3-Clause for the original parts |
| Tuned gait | [`walking/models/tuned_gait.npz`](walking/models/tuned_gait.npz) | BinWalker's walking policy, described in the development records as trained further | BSD-3-Clause for the original weights |

The mesh files were compared byte by byte with the sources named above and are identical.

If you use the robot, please cite the BinWalker paper. The entry is in [`robot/third_party/binwalker/README.md`](robot/third_party/binwalker/README.md) and in [`CITATION.cff`](CITATION.cff).

## Installed as a dependency

| What | License |
|---|---|
| [Graph-as-Policy](https://github.com/graph-robots/graph-as-policy) (UC Berkeley), commit `e572392`: runs the decision graph | Apache-2.0 (runner), MIT (`gap-core`) |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Apache-2.0 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | MIT |
| [NumPy](https://numpy.org/), [SciPy](https://scipy.org/) | BSD-3-Clause |
| [Pillow](https://python-pillow.org/) | MIT-CMU |
| [PyYAML](https://pyyaml.org/) | MIT |

The exact versions are in `uv.lock`.

## Downloaded by a script

The textures, plant models, rock scans and sky images in the pictures come from [Poly Haven](https://polyhaven.com/) and [ambientCG](https://ambientcg.com/). All are CC0. [`forest/assets/LICENSES.md`](forest/assets/LICENSES.md) names every asset and its author, and `scripts/fetch_assets.py` downloads them.

## Used for the pictures

[Blender](https://www.blender.org/) rendered the pictures of the forest. The pictures of the robot in the detailed forest are replays of recorded motion in a viewer built with [three.js](https://threejs.org/) (MIT). Neither is part of this repository.
