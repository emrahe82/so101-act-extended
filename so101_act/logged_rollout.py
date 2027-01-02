"""LeRobot 0.7.1 rollout with the project's RGB pair and FK ACT loader."""
import argparse
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
from .shadow import weights
from .shadow_policy import Model, NAMES
from .rollout_rgb import cameras


def guarded_scene(robot, read, pair, logger):
    """On camera failure stop the session, leaving motor torque unchanged."""
    try:
        scene, wrist, _ = read()
        pair[:] = [scene, wrist]
        return scene
    except Exception:
        if isinstance(robot.bus, CheckBus):
            raise
        robot.config.disable_torque_on_disconnect = False
        print("CAMERA FAULT: torque may remain ON after exit. Support arm before power off or reconnect.", flush=True)
        print("After exit, support arm and payload BEFORE releasing: python -m so101_act.release", flush=True)
        try:
            bus = robot.bus
            pos = bus.sync_read("Present_Position", normalize=False)
            if set(pos) != set(bus.motors) or not all(
                isinstance(v, (int, np.integer)) and 0 <= v <= 4095 for v in pos.values()
            ):
                raise ValueError("Invalid raw STS3215 positions")
            bus.sync_write("Goal_Position", dict(pos), normalize=False)
            if bus.sync_read("Goal_Position", normalize=False) != pos:
                raise RuntimeError("Goal register mismatch")
            logger.event("hold_goal_matched")
            print("Current pose requested. Goal registers matched. Physical hold not verified.", flush=True)
        except Exception as err:
            logger.event("hold_unconfirmed", error=str(err))
            print(f"HOLD UNCONFIRMED: {err}. Previous targets may still be active.", flush=True)
        raise


class RGB:
    height, width, use_rgb = 480, 640, True
    is_connected = False

    def __init__(self, read):
        self.read_latest = read

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False


class CheckBus:
    """In-memory bus for --check only. No serial port or torque."""
    is_connected = False
    is_calibrated = True

    def __init__(self):
        self.q = dict.fromkeys([k[:-4] for k in NAMES], 0.)
        self.motors = self.q.copy()
        self.count = 0

    def connect(self):
        self.is_connected = True

    def disconnect(self, *args, **kwargs):
        self.is_connected = False

    def sync_read(self, key, **kwargs):
        assert key == "Present_Position"
        return self.q.copy()

    def sync_write(self, key, values, **kwargs):
        assert key == "Goal_Position" and values.keys() == self.q.keys()
        if not np.isfinite(list(values.values())).all():
            raise ValueError("Non-finite prediction")
        self.q.update(values)
        self.count += 1


def main(log):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--wrist", type=int, default=0)
    p.add_argument("--serial")
    p.add_argument("--device", default="auto")
    p.add_argument("--seconds", type=int, choices=range(21), metavar="0..20", default=1)
    run = p.add_mutually_exclusive_group()
    run.add_argument("--live", action="store_true")
    run.add_argument("--camera-test", action="store_true")
    run.add_argument("--check", action="store_true")
    method = p.add_mutually_exclusive_group()
    method.add_argument("--chunk", type=int, choices=range(1,101), metavar="1..100")
    method.add_argument("--temporal-ensemble", type=float)
    p.add_argument("--fps-tolerance", type=int, choices=range(21), metavar="0..20", default=15)
    args = p.parse_args()
    args.check = not args.live
    if args.check and not args.seconds:
        p.error("Use a finite duration for --check")
    log.event("config", model=args.model.name, live=args.live, real_cameras=args.live or args.camera_test, seconds=args.seconds, chunk=(1 if args.temporal_ensemble is not None else args.chunk or 50), ensemble=args.temporal_ensemble)
    coeff = args.temporal_ensemble
    if coeff is not None and (not math.isfinite(coeff) or coeff < 0):
        p.error("Expected a finite nonnegative coefficient")

    from lerobot.rollout import context, RolloutConfig
    from lerobot.scripts.lerobot_rollout import rollout
    from lerobot.robots.so_follower import SOFollower, SO101FollowerConfig
    from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
    from lerobot.rollout.strategies.base import BaseStrategy
    from lerobot.rollout.strategies.core import build_dataset_frame, OBS_STR

    with weights(args.model) as folder:
        model = Model(folder, args.device)
        policy = model.model
        cfg = policy.config
        cfg.pretrained_path = str(folder)
        cfg.temporal_ensemble_coeff = coeff
        cfg.n_action_steps = 1 if coeff is not None else (args.chunk or 50)
        if coeff is not None:
            policy.temporal_ensembler = ACTTemporalEnsembler(coeff, cfg.chunk_size)
        policy.reset()
        robot_cfg = SO101FollowerConfig(port="COM7" if args.live else "NO_SERIAL",
                                        id="follower_arm_gray", use_degrees=True, cameras={})
        options = RolloutConfig(robot=robot_cfg, policy=cfg, device=model.device, fps=30.,
                                duration=float(args.seconds), interactive=args.live,
                                return_to_initial_position=False, play_sounds=False,
                                task="Pick up the object and place it in the target area.")
        print(args.model.resolve(), model.label, model.device,
              "chunk", cfg.n_action_steps, "ensemble", coeff, flush=True)
        print("LIVE COM7 / /stop releases torque | CAMERA FAULT leaves torque enabled" if args.live
              else ("CAMERA TEST / simulated motors" if args.camera_test else "CHECK / synthetic images and motor bus"), flush=True)
        if args.live:
            robot = SOFollower(robot_cfg)
        else:
            import sys
            module = sys.modules[SOFollower.__module__]
            bus = CheckBus()
            with patch.object(module, "SerialMotorsBus", return_value=bus, create=True):
                robot = SOFollower(robot_cfg)
            robot.bus = bus
            robot.configure = lambda: None

        original = BaseStrategy.run
        def warm(strategy, ctx):
            engine = ctx.policy.inference
            log.event("warmup")
            if not getattr(engine, "_timed_once", False):
                engine.get_action = log.timed(engine.get_action, "infer")
                engine._timed_once = True
            try:
                for _ in range(2):
                    if ctx.runtime.shutdown_event.is_set():
                        return
                    engine.reset()
                    obs = ctx.hardware.robot_wrapper.get_observation()
                    obs = strategy._process_observation_and_notify(ctx.processors, obs)
                    frame = build_dataset_frame(ctx.data.dataset_features, obs, prefix=OBS_STR)
                    if engine.get_action(frame) is None:
                        raise RuntimeError("Warmup failed")
            finally:
                engine.reset()
            if not ctx.runtime.shutdown_event.is_set():
                log.event("run")
                try:
                    return original(strategy, ctx)
                finally:
                    log.event("run_end")

        robot.get_observation = log.timed(robot.get_observation, "observe")
        robot.send_action = log.timed(robot.send_action, "send")
        policy.predict_action_chunk = log.timed(policy.predict_action_chunk, "predict_host")
        if args.camera_test:
            print("REAL CAMERAS / SIMULATED MOTORS / NO SERIAL", flush=True)
            args.check = False
        with cameras(args, policy.reset) as read:
            pair = []
            def scene():
                return guarded_scene(robot, read, pair, log)
            robot.cameras = {"environment": RGB(scene), "wrist": RGB(lambda: pair[1])}
            # Scope the two factories and worker warmup to this process and run.
            with (patch.object(context, "make_robot_from_config", lambda config: robot),
                  patch.object(context, "_load_pretrained_policy", lambda config: policy),
                  patch.object(BaseStrategy, "run", warm)):
                from .cadence_filter import cadence_warnings
                with cadence_warnings(args.fps_tolerance):
                    rollout(options)
            if not args.live:
                print("Simulated sends:", robot.bus.count)
                if not robot.bus.count:
                    raise RuntimeError("No actions dispatched")


if __name__ == "__main__":
    from .flightlog import Log
    with Log() as log, log.cameras():
        main(log)
