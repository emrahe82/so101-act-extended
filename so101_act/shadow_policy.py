"""Offline ACT worker. Input: RGB and encoder samples. Output: display geometry only."""

import os
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from .kinematics import RobotFK

NAMES = tuple(
    k + ".pos"
    for k in (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    )
)
CAMS = ("observation.images.environment", "observation.images.wrist")


def geometry(fk, q):
    pose = fk.poses(dict(zip(NAMES, q, strict=True)))
    t, R = pose["moving_jaw_so101_v1"]
    return np.array([pose["gripper"][0], t + R @ fk.fit["mount_translation_m"]]) * 1000


def project(fk, actions):
    if actions.shape != (100, 6) or not np.isfinite(actions).all():
        raise ValueError("Expected finite 100 x 6 predictions")
    path = []
    outside = []
    lo, hi = fk.model.jnt_range.T
    for q in actions:
        path.append(geometry(fk, q))
        v = fk.data.qpos
        outside.append(bool(((v < lo - 1e-6) | (v > hi + 1e-6)).any()))
    return np.array(path), np.array(outside)


class Model:
    def __init__(self, folder, device):
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        torch.set_num_threads(min(4, max(1, (os.cpu_count() or 4) // 2)))
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        folder = Path(folder)
        cfg = ACTConfig.from_pretrained(folder)
        cfg.device = device
        cfg.pretrained_backbone_weights = None
        if (
            set(cfg.input_features) != {*CAMS, "observation.state"}
            or cfg.chunk_size != 100
            or cfg.n_obs_steps != 1
        ):
            raise ValueError("Expected SO101 vanilla ACT / two RGB views / 100 steps")
        self.model = ACTPolicy.from_pretrained(folder, config=cfg).to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            cfg,
            pretrained_path=folder,
            preprocessor_overrides={"device_processor": {"device": device}},
        )

    def predict(self, q, env, wrist):
        import torch

        with torch.inference_mode():
            obs = {
                "observation.state": torch.as_tensor(q, dtype=torch.float32).reshape(
                    1, 6
                )
            }
            for k, x in zip(CAMS, (env, wrist), strict=True):
                if x.shape != (480, 640, 3) or x.dtype != np.uint8:
                    raise ValueError("Expected 640x480 RGB8")
                obs[k] = (
                    torch.from_numpy(np.ascontiguousarray(x))
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .float()
                    / 255
                )
            return (
                self.post(self.model.predict_action_chunk(self.pre(obs)))[0]
                .cpu()
                .numpy()
            )


def worker(folder, settings, device, inbox, results):
    import traceback

    try:
        fk = RobotFK(settings)
        m = Model(folder, device)
        black = np.zeros((480, 640, 3), np.uint8)
        project(fk, m.predict(np.zeros(6), black, black))
        results.put(("ready", m.device))
        while True:
            item = inbox.get()
            if item is None:
                break
            stamp, q, x, w = item
            start = clock()
            actions = m.predict(q, x, w)
            path, flags = project(fk, actions)
            names = [k[:-4] for k in NAMES]
            mapping = [fk.mapping[n] for n in names]
            scale = np.array([d["scale_rad_per_unit"] for d in mapping])
            scale[-1] *= fk.fit["gripper_gain"]
            offset = np.array([d["offset_rad"] for d in mapping]) + np.deg2rad(
                [fk.fit["offset_deg"][n] for n in names]
            )
            chunk = np.vstack([q, actions]) * scale + offset
            results.put(("path", stamp, path, flags, (clock() - start) * 1000, chunk))
    except Exception:  # noqa: BLE001 - relay worker traceback
        results.put(("error", traceback.format_exc()))
