"""Offline FK for D50 One calibration profiles. No motor or camera access."""
import json
import math
from pathlib import Path

import numpy as np


class RobotFK:
    def __init__(self, settings):
        import mujoco as mj

        settings = Path(settings)
        config = json.loads((settings / "calibration.json").read_text(encoding="utf8"))
        self.mapping = config["mapping"]
        self.fit = config["fit"]
        self.mj = mj
        self.model = mj.MjModel.from_xml_path(str(settings / "skeleton.xml"))
        self.data = mj.MjData(self.model)
        if len(self.mapping) != 6 or self.model.nq != 6:
            raise ValueError("Expected the six-axis D50 One skeleton")

    def poses(self, state):
        """Return body origins and orientations in the robot base frame, in metres."""
        for name, item in self.mapping.items():
            scale = item["scale_rad_per_unit"]
            if name == "gripper":
                scale *= self.fit["gripper_gain"]
            angle = (float(state[item["feature"]]) * scale + item["offset_rad"]
                     + math.radians(self.fit["offset_deg"][name]))
            if not math.isfinite(angle):
                raise ValueError(f"Invalid encoder value for {name}")
            self.data.joint(item["joint"]).qpos[0] = angle
        self.mj.mj_forward(self.model, self.data)
        base = self.data.body("base")
        world_to_base = base.xmat.reshape(3, 3).T
        result = {}
        for name in ("gripper", "moving_jaw_so101_v1"):
            body = self.data.body(name)
            position = world_to_base @ (body.xpos - base.xpos)
            rotation = world_to_base @ body.xmat.reshape(3, 3)
            result[name] = (position, rotation)
        return result

    def tips(self, state, offsets_m):
        """Apply measured, body-local 3D fingertip offsets. Never infer these offsets."""
        points = {}
        for name, (position, rotation) in self.poses(state).items():
            offset = np.asarray(offsets_m[name], dtype=float)
            if offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError(f"Invalid fingertip offset for {name}")
            points[name] = position + rotation @ offset
        return points
