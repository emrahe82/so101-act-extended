"""Offline ACT worker. Input: RGB and encoder samples. Output: display geometry only."""

import json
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
            raise ValueError("Expected SO101 ACT / two RGB views / 100 steps")
        from safetensors.torch import load_file

        self.model = ACTPolicy(cfg)
        profile = folder / "fk_profile.json"
        self.label = "Vanilla"
        if profile.exists():
            from .shadow_fk import attach

            data = json.loads(profile.read_text(encoding="utf8"))
            if tuple(data["names"]) != NAMES or data["variant"] not in ("B", "C"):
                raise ValueError("Wrong FK variant or motor order")
            attach(self.model.model, data)
            self.label = "FK " + data["variant"]
        self.model.load_state_dict(load_file(folder / "model.safetensors"), strict=True)
        self.model.to(device).eval()
        self.order = [list(cfg.image_features).index(k) for k in CAMS]
        self.stats = {}
        self.pre, self.post = make_pre_post_processors(
            cfg,
            pretrained_path=folder,
            preprocessor_overrides={"device_processor": {"device": device}},
        )

    def predict(self, q, env, wrist, selection=None):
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
            inputs = self.pre(obs)
            handles, captured = [], []

            def request(module, args, kwargs):
                return args, dict(kwargs, need_weights=True, average_attn_weights=False)

            def collect(module, args, output):
                captured.append(output[1])

            try:
                if selection is not None:
                    layer = self.model.model.decoder.layers[-1].multihead_attn
                    handles.append(
                        layer.register_forward_pre_hook(request, with_kwargs=True)
                    )
                    handles.append(layer.register_forward_hook(collect))
                before = clock()
                actions = (
                    self.post(self.model.predict_action_chunk(inputs))[0].cpu().numpy()
                )
            finally:
                for h in handles:
                    h.remove()
            finish = clock()
            self.stats = dict(
                label=self.label,
                infer=(finish - before) * 1000,
                mb=torch.cuda.memory_allocated() / 2**20
                if self.device == "cuda"
                else None,
            )
            if selection is not None:
                head, query = selection
                a = captured[0][0]
                total = 602 if self.label == "Vanilla" else 623
                if tuple(a.shape) != (8, 100, total):
                    raise ValueError(f"Unexpected attention dimensions {a.shape}")
                a = a.mean(0) if head < 0 else a[head]
                w = (a.mean(0) if query < 0 else a[query]).float().cpu().numpy()
                if not np.isfinite(w).all() or abs(w.sum() - 1) > 0.001:
                    raise ValueError("Invalid attention weights")
                maps = w[2:602].reshape(2, 15, 20)[self.order]
                self.stats.update(
                    selection=selection,
                    maps=maps * total,
                    shares=np.array([*maps.sum((1, 2)), w[1], w[602:].sum(), w[0]])
                    * 100,
                    total=total,
                    reduce=(clock() - finish) * 1000,
                )
            return actions


def worker(folder, settings, device, inbox, results):
    import traceback

    try:
        fk = RobotFK(settings)
        m = Model(folder, device)
        black = np.zeros((480, 640, 3), np.uint8)
        project(fk, m.predict(np.zeros(6), black, black))
        results.put(("ready", m.device, m.label))
        while True:
            item = inbox.get()
            if item is None:
                break
            stamp, q, x, w, selection = item
            start = clock()
            try:
                actions = m.predict(q, x, w, selection)
            except Exception as exc:
                if selection is None:
                    raise
                print("Attention disabled:", exc, flush=True)
                actions = m.predict(q, x, w)
                m.stats["error"] = str(exc)
            path, flags = project(fk, actions)
            names = [k[:-4] for k in NAMES]
            mapping = [fk.mapping[n] for n in names]
            scale = np.array([d["scale_rad_per_unit"] for d in mapping])
            scale[-1] *= fk.fit["gripper_gain"]
            offset = np.array([d["offset_rad"] for d in mapping]) + np.deg2rad(
                [fk.fit["offset_deg"][n] for n in names]
            )
            chunk = np.vstack([q, actions]) * scale + offset
            results.put(
                ("path", stamp, path, flags, (clock() - start) * 1000, chunk, m.stats)
            )
    except Exception:  # noqa: BLE001 - relay worker traceback
        results.put(("error", traceback.format_exc()))
