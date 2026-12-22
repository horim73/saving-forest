# Files from BinWalker

Source: [iit-DLSLab/trash-collection-isaaclab](https://github.com/iit-DLSLab/trash-collection-isaaclab), commit `76c51c4c08e5762d00c75f36cb07aa3e525d6990`, by the Dynamic Legged Systems lab, Istituto Italiano di Tecnologia. BSD-3-Clause, see [LICENSE](LICENSE).

Every file here is an unchanged copy:

| Here | In BinWalker | What it is |
|---|---|---|
| `aliengo/*.stl` | `deploy/mujoco/models/aliengo/assets/` | body and legs of the Unitree AlienGo; made by Unitree Robotics (BSD-3-Clause), see below and [aliengo/LICENSE](aliengo/LICENSE) |
| `z1/*.stl` | `deploy/mujoco/models/z1/assets/` | the Unitree Z1 arm and its gripper; made by Unitree Robotics (BSD-3-Clause), the same files as `unitree_z1/assets/` in [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_z1), see [z1/LICENSE](z1/LICENSE) |
| `trash_box.stl` | `deploy/mujoco/models/trash_box.stl` | the bin |
| `policy/exported/policy.onnx`, `policy/env.yaml` | `tested_policies/locomotion/rough/` | the trained walking policy and its settings |
| `locomotion_policy_wrapper.py` | `deploy/locomotion_policy_wrapper.py` | turns the robot's state into the policy's input |

## Where the AlienGo body comes from

The five files in `aliengo/` were made by Unitree Robotics. They are byte for byte the files in `data/aliengo/meshes/` of [unitreerobotics/unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco/tree/f3300ff1bf0ab9efbea0162717353480d9b05d73/data/aliengo/meshes) at commit `f3300ff`, which Unitree published there under BSD-3-Clause. Later versions of that repository no longer contain the AlienGo. BinWalker and [gym-quadruped](https://github.com/iit-DLSLab/gym-quadruped) carry the same files.

## What I changed, outside this folder

- [`robot/models/robot_with_bin.xml`](../../models/robot_with_bin.xml) combines BinWalker's `aliengo_z1.xml`, `aliengo.xml` and `z1.xml` in one file. New in it: a hinge and a motor that tip the bin, and walls that a can can touch.
- [`robot/binwalker_policy.py`](../../binwalker_policy.py) loads the wrapper unchanged, but computes the direction of gravity with numpy and reads `env.yaml` without Isaac Lab.
- [`walking/models/tuned_gait.npz`](../../../walking/models/tuned_gait.npz) is the second walking policy. It is described in the development records as a version of BinWalker's policy trained further for faster walking, starting from `policy.onnx`. The complete training history is not included in this repository. Because it derives from BinWalker's policy, BinWalker's license applies to it too.

## Cite

```bibtex
@inproceedings{turrisi26littercollection,
  author={Turrisi, Giulio and Bratta, Angelo and Minelli, Giovanni and Abati, Gabriel Fischer and Rad, Amir H. and Virgolino Soares, João Carlos and Semini, Claudio},
  booktitle={2026 IEEE/ASME International Conference on Advanced Intelligent Mechatronics (AIM)},
  title={BinWalker: Development and Field Evaluation of a Quadruped Manipulator Platform for Sustainable Litter Collection},
  year={2026},
  doi={10.1109/AIM65483.2026.11658311}
}
```
