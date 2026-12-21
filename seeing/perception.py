"""What the robot sees: depth images from its own cameras in, cans with a position and an axis out.

Nothing here reads where the cans really are. The simulator renders a depth image from the camera on the robot; the pixels that
show the robot's own arm and legs are removed; the rest goes through the detector.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import mujoco
import numpy as np

from seeing.cameras import DOWN_CAMERA, SEARCH_CAMERA
from seeing.can_shape import is_can_sized, measure_objects, name_of
from seeing.objects import DetectorParams

NEAR_M, FAR_M = 0.05, 60.0
MOUNTS = (SEARCH_CAMERA, DOWN_CAMERA)
PARAMS = {
    "search": DetectorParams(),
    # the down camera sees less than a metre of ground: smaller window, more points needed
    "down": DetectorParams(min_range_m=0.15, max_range_m=1.5, ground_window_m=0.40, min_points=60, object_h_max_m=0.28),
}
VISIBLE_GROUPS = (0, 1, 2, 3)
HIDDEN_GROUP = 5


@dataclass
class Detection:
    world_xyz: tuple
    class_guess: str  # can | bottle | litter
    confidence: float
    range_m: float
    camera: str
    axis: tuple
    fit_ok: bool  # the can shape fits the points well; otherwise the position is only the middle of the visible points


@dataclass
class Frame:
    depth: np.ndarray
    T_world_optical: np.ndarray


class PerceptionService:
    """Renders on private copies of the model, so looking never touches the simulation."""

    mounts = MOUNTS

    def __init__(self, model, data, margin_m=0.02, dilate_px=1):
        self.live = data
        self.model = copy.copy(model)
        self.model.vis.map.znear = NEAR_M / self.model.stat.extent
        self.model.vis.map.zfar = FAR_M / self.model.stat.extent
        self.data = mujoco.MjData(self.model)
        self.trunk = self.model.body("trunk").id
        self.opt = mujoco.MjvOption()
        for g in range(6):
            self.opt.geomgroup[g] = 1 if g in VISIBLE_GROUPS else 0
        self.renderers = {m.name: mujoco.Renderer(self.model, m.intrinsics.height, m.intrinsics.width) for m in MOUNTS}
        self.margin, self.dilate = float(margin_m), int(dilate_px)
        self._robot_only_model()
        self.last = {}

    def _robot_only_model(self):
        """A second copy in which everything but the robot is invisible: its depth image is the mask of the robot itself."""
        m = copy.deepcopy(self.model)
        robot_geom = m.body_rootid[m.geom_bodyid] == self.trunk
        m.geom_group[~robot_geom] = HIDDEN_GROUP
        self.robot_qpos = np.zeros(m.nq, bool)
        for j in np.flatnonzero(m.body_rootid[m.jnt_bodyid] == self.trunk):
            a, n = int(m.jnt_qposadr[j]), {0: 7, 1: 4, 2: 1, 3: 1}[int(m.jnt_type[j])]
            self.robot_qpos[a : a + n] = True
        self.robot_model, self.robot_data = m, mujoco.MjData(m)
        self.robot_opt = mujoco.MjvOption()
        for g in range(6):
            self.robot_opt.geomgroup[g] = 0 if g == HIDDEN_GROUP else self.opt.geomgroup[g]
        self.robot_renderers = {x.name: mujoco.Renderer(m, x.intrinsics.height, x.intrinsics.width) for x in MOUNTS}

    # ------------------------------------------------------------------ rendering
    @staticmethod
    def _depth(renderer, data, opt, T, intr, far):
        """Depth image from an optical frame T (the scene camera is placed by hand)."""
        renderer.enable_depth_rendering()
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        renderer.update_scene(data, camera=cam, scene_option=opt)
        top = renderer.scene.camera[0].frustum_near * np.tan(np.radians(intr.vfov_deg) / 2)
        for k in range(2):
            c = renderer.scene.camera[k]
            c.pos[:], c.forward[:], c.up[:] = T[:3, 3], T[:3, 2], -T[:3, 1]
            c.frustum_top, c.frustum_bottom, c.frustum_center = top, -top, 0.0
            c.frustum_width = top * intr.width / intr.height
        depth = renderer.render().astype(np.float32)
        renderer.disable_depth_rendering()
        depth[depth >= far * 0.999] = np.inf
        return depth

    def _robot_depth(self, mount, T):
        m, d = self.robot_model, self.robot_data
        q = m.qpos0.copy()
        q[self.robot_qpos] = self.live.qpos[self.robot_qpos]
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        far = m.vis.map.zfar * m.stat.extent
        return self._depth(self.robot_renderers[mount.name], d, self.robot_opt, T, mount.intrinsics, far)

    def _look(self, mount) -> Frame:
        T_trunk = np.eye(4)
        T_trunk[:3, :3] = self.data.xmat[self.trunk].reshape(3, 3)
        T_trunk[:3, 3] = self.data.xpos[self.trunk]
        T = T_trunk @ mount.T_trunk_optical
        depth = self._depth(self.renderers[mount.name], self.data, self.opt, T, mount.intrinsics, FAR_M)
        robot = self._robot_depth(mount, T)
        mask = np.isfinite(robot) & (depth >= robot - self.margin)
        for _ in range(self.dilate):
            m = mask.copy()
            m[1:] |= mask[:-1]
            m[:-1] |= mask[1:]
            m[:, 1:] |= mask[:, :-1]
            m[:, :-1] |= mask[:, 1:]
            mask = m
        depth = depth.copy()
        depth[mask] = np.inf
        return Frame(depth, T)

    # ------------------------------------------------------------------ detection
    def perceive(self) -> list[Detection]:
        """One look with both cameras -> detections, nearest first. The frames stay available in `last`."""
        self.data.qpos[:] = self.live.qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        found, self.last = [], {}
        for mount in MOUNTS:
            frame = self.last[mount.name] = self._look(mount)
            params, eye = PARAMS[mount.name], frame.T_world_optical[:3, 3]
            for o in measure_objects(frame.depth, mount.intrinsics, frame.T_world_optical, params):
                far_m = np.linalg.norm(o["xyz"] - np.asarray(eye))
                if is_can_sized(o) and np.isfinite(o["xyz"]).all() and far_m <= params.max_range_m:
                    found.append(self._detection(o, mount.name, eye))
        return self._merge(found)

    @staticmethod
    def _detection(o, camera, eye) -> Detection:
        fit = o["fit"]
        points = 0.5 * min(o["n_points"] / 300, 1)
        conf = float(np.clip(points + 0.3 * (1 - min(fit.rms_m / 0.01, 1)) + 0.2 * fit.inliers, 0, 1))
        distance = float(np.linalg.norm(o["xyz"] - eye))
        return Detection(tuple(o["xyz"]), name_of(fit.length_m), conf, distance, camera, tuple(fit.axis), o["trusted"])

    @staticmethod
    def _merge(found, radius=0.12):
        """Both cameras may see the same can: keep the more confident detection."""
        keep = []
        for d in sorted(found, key=lambda d: -d.confidence):
            if all(np.linalg.norm(np.asarray(d.world_xyz) - np.asarray(k.world_xyz)) > radius for k in keep):
                keep.append(d)
        return sorted(keep, key=lambda d: d.range_m)

    def close(self):
        for r in (*self.renderers.values(), *self.robot_renderers.values()):
            r.close()
