"""Independent visual model, driven exclusively by calibrated FK qpos."""

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2 as cv
import numpy as np


def simplified(path):
    tree = ET.parse(path / "skeleton.xml")
    root = tree.getroot()
    bodies = {b.get("name"): b for b in root.iter("body")}
    for b in bodies.values():
        for geom in b.findall("geom"):
            b.remove(geom)

    def part(name, shape, size, pos, color="0.63 0.72 0.78", **kw):
        ET.SubElement(
            bodies[name],
            "geom",
            type=shape,
            size=size,
            pos=pos,
            rgba=color + " 1",
            **kw,
        )

    dark = ".13 .19 .25"
    blue = ".12 .46 .58"
    part("base", "box", ".047 .039 .009", ".016 0 .009", dark)
    part("base", "box", ".033 .030 .020", ".027 0 .033")
    part("base", "cylinder", ".030 .006", ".0388 0 .056", blue)
    part("shoulder", "box", ".030 .021 .023", "-.015 0 -.031", dark)
    for name, length, dy in [
        ("upper_arm", 0.11257, -0.028),
        ("lower_arm", 0.1349, 0.0052),
    ]:
        angle = np.arctan2(-dy, length)
        for z in [-0.002, 0.038]:
            part(
                name,
                "box",
                f"{length / 2} .014 .004",
                f"{-length / 2} {dy / 2} {z}",
                euler=f"0 0 {angle}",
            )
            part(
                name,
                "box",
                f"{length * 0.29} .004 .0045",
                f"{-length / 2} {dy / 2} {z}",
                blue,
                euler=f"0 0 {angle}",
            )
        part(name, "box", ".021 .016 .016", f"{-length + 0.013} {dy} .018", dark)
    for name in ("upper_arm", "lower_arm", "wrist"):
        part(name, "box", ".018 .015 .018", "0 0 .018", dark)
        for z in [-0.003, 0.039]:
            part(name, "cylinder", ".016 .004", f"0 0 {z}")
            part(name, "cylinder", ".011 .005", f"0 0 {z}", blue)
            part(name, "cylinder", ".005 .006", f"0 0 {z}", dark)
    part("wrist", "box", ".018 .024 .019", "0 -.035 .018", dark)
    part("wrist", "cylinder", ".021 .006", "0 -.055 .018", blue, euler="1.5708 0 0")
    part("gripper", "box", ".021 .022 .021", ".015 0 -.004", dark)
    part("gripper", "box", ".006 .012 .032", "-.007 0 -.050")
    part("gripper", "box", ".002 .012 .014", ".001 0 -.070", blue)
    jaw = "moving_jaw_so101_v1"
    part(jaw, "cylinder", ".012 .019", "0 0 .019", blue)
    part(jaw, "box", ".006 .030 .012", "0 -.028 .019")
    part(jaw, "box", ".003 .013 .012", "-.007 -.048 .019", blue)
    return ET.tostring(root, encoding="unicode")


def find_model(explicit):
    if explicit:
        return Path(explicit)
    rel = Path("mujoco_menagerie/robotstudio_so101/scene.xml")
    for base in [
        Path.cwd(),
        Path("C:/lerobot/so101_alignment"),
        Path("C:/lerobot"),
        Path.home(),
        Path("C:/"),
    ]:
        if (base / rel).is_file():
            return base / rel
    return None


class Visual:
    def __init__(self, fk, settings, explicit=None):
        self.settings = settings
        self.fk = fk
        mj = fk.mj
        scene = find_model(explicit)
        if scene:
            m = mj.MjModel.from_xml_path(str(scene.resolve()))
            self.label = "Menagerie"
        else:
            m = mj.MjModel.from_xml_string(simplified(settings))
            self.label = "Simplified"
        self.m = m
        self.d = mj.MjData(m)
        self.pairs = [
            (m.joint(j.name).qposadr[0], j.qposadr[0])
            for j in (fk.model.joint(i) for i in range(fk.model.njnt))
        ]
        m.body("base")
        m.mat_reflectance[:] = 0
        m.vis.headlight.active = 1
        m.vis.headlight.ambient[:] = [0.52, 0.55, 0.6]
        m.vis.headlight.diffuse[:] = [0.64, 0.63, 0.59]
        m.geom_rgba[m.geom_bodyid == 0, 3] = 0
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, 640)
        m.vis.global_.offheight = max(m.vis.global_.offheight, 480)
        self.renderer = mj.Renderer(m, height=480, width=640)
        self.key = None
        print("MuJoCo visual:", scene or self.label, flush=True)

    def close(self):
        self.renderer.close()

    def paint(self, im, view, camera, simulated=None):
        mj = self.fk.mj
        for dst, src in self.pairs:
            self.d.qpos[dst] = self.fk.data.qpos[src]
        if simulated is not None:
            from .replay_dynamics import NAMES

            for n, value in zip(NAMES, simulated, strict=True):
                self.d.joint(n).qpos[0] = value
        mj.mj_forward(self.m, self.d)
        base = self.d.body("base")
        B = base.xmat.reshape(3, 3)
        self.renderer.update_scene(self.d)
        scene = self.renderer.scene
        scene.flags[mj.mjtRndFlag.mjRND_SKYBOX] = 0
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        perspective = camera is not None and camera.R is not None
        if perspective:
            R = camera.R
            eye = -R.T @ camera.t / 1000
        else:
            a, e = view.az, view.el
            right = np.array([np.cos(a), -np.sin(a), 0])
            down = np.array(
                [-np.sin(a) * np.sin(e), -np.cos(a) * np.sin(e), -np.cos(e)]
            )
            R = np.array([right, down, np.cross(right, down)])
            eye = np.array([0.16, 0, 0.155]) - R[2] * 1.4
        for cam in scene.camera:
            cam.pos[:] = base.xpos + B @ eye
            cam.forward[:] = B @ R[2]
            cam.up[:] = -B @ R[1]
            cam.frustum_near = 0.01
            cam.frustum_far = 5
            cam.orthographic = int(not perspective)
            cam.frustum_center = 0
            h = 0.01 * 240 / (440 * view.zoom) if perspective else 0.305 / view.zoom
            cam.frustum_bottom = -h
            cam.frustum_top = h
            cam.frustum_width = 0
        rgb = self.renderer.render()
        if perspective:
            key = (id(camera), view.zoom)
            if key != self.key:
                y, x = np.indices((610, 844), np.float32)
                uv = np.stack([x - 422, y - 304], -1) * (2048 / (788 * view.zoom)) + [
                    1024,
                    768,
                ]
                rays = cv.undistortPoints(
                    uv.reshape(-1, 1, 2), camera.K, camera.dist
                ).reshape(610, 844, 2)
                self.maps = (rays * (440 * view.zoom) + [319.5, 239.5]).astype(
                    np.float32
                )
                self.key = key
            rgb = cv.remap(rgb, self.maps, None, cv.INTER_LINEAR)
        else:
            rgb = cv.resize(rgb, (813, 610))
        x = 1058 - rgb.shape[1] // 2
        roi = im[114:724, x : x + rgb.shape[1]]
        cv.copyTo(
            cv.cvtColor(rgb, cv.COLOR_RGB2BGR), cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), roi
        )
