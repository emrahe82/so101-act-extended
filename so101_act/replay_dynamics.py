"""Offline SO-101 action replay. No camera, serial, LeRobot or policy access."""

import argparse
import csv
import html
import json
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from pathlib import Path

import mujoco as mj
import numpy as np

NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]
DEMO = "so101_pickplace_20261231_173723_262076"


def folder(path, tmp):
    if not path:
        path = next(
            (
                p
                for d in [Path("local/datasets"), Path.home() / "Downloads"]
                for p in [d / DEMO, d / (DEMO + ".zip")]
                if p.exists()
            ),
            None,
        )
    if not path:
        raise SystemExit("Specify --dataset PATH to the raw recording folder or ZIP.")
    if path.is_dir():
        return path / "d50" if (path / "d50").is_dir() else path
    with zipfile.ZipFile(path) as z:
        roots = [
            k[: -len("settings/calibration.json")]
            for k in z.namelist()
            if k.endswith("d50/settings/calibration.json")
        ]
        if len(roots) != 1:
            raise ValueError("Expected one recording")
        dest = Path(tmp)
        (dest / "settings").mkdir()
        for k in z.namelist():
            if k.startswith(roots[0]):
                rel = k[len(roots[0]) :]
                if rel in ["settings/calibration.json", "settings/skeleton.xml"] or (
                    rel.startswith("ep_")
                    and rel.endswith(".jsonl")
                    and Path(rel).name == rel
                ):
                    (dest / rel).write_bytes(z.read(k))
        return dest


def reduced(settings):
    # Diagnostic only. Menagerie robotstudio_so101/so101.xml defaults, no collisions.
    root = ET.parse(settings / "skeleton.xml").getroot()
    for body in root.iter("body"):
        for geom in body.findall("geom"):
            body.remove(geom)
    ET.SubElement(
        root,
        "option",
        integrator="implicitfast",
        timestep=".005",
        cone="elliptic",
        iterations="10",
        ls_iterations="20",
        impratio="10",
    )
    act = ET.SubElement(root, "actuator")
    for j in root.iter("joint"):
        j.attrib.update(damping=".60", frictionloss=".052", armature=".028")
        ET.SubElement(
            act,
            "position",
            name=j.get("name"),
            joint=j.get("name"),
            kp="998.22",
            kv="2.731",
            forcerange="-2.94 2.94",
            ctrlrange=j.get("range"),
        )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def load_rows(file, c):
    rows = [json.loads(x) for x in file.read_text().splitlines() if x.strip()]
    if len(rows) < 2 or any(r["frame_index"] != i for i, r in enumerate(rows)):
        raise ValueError("Use untrimmed contiguous raw episodes")
    t = np.array([r["motor_s"] for r in rows], float)
    t -= t[0]
    q = np.array([[r["q"][c["mapping"][n]["feature"]] for n in NAMES] for r in rows])
    a = np.array([r["action"] for r in rows])
    if (
        q.shape != a.shape
        or not np.isfinite(np.column_stack([t, q, a])).all()
        or (np.diff(t) <= 0).any()
    ):
        raise ValueError("Invalid state/action/timing")
    fit = c["fit"]
    scale = np.array([c["mapping"][n]["scale_rad_per_unit"] for n in NAMES])
    scale[-1] *= fit["gripper_gain"]
    offset = np.array(
        [
            c["mapping"][n]["offset_rad"] + np.deg2rad(fit["offset_deg"][n])
            for n in NAMES
        ]
    )
    return t, q * scale + offset, a * scale + offset


def replay(m, t, q, a):
    joint = [m.joint(n) for n in NAMES]
    addr = [j.qposadr[0] for j in joint]
    ids = [m.actuator(n).id for n in NAMES]
    if (
        m.nu != 6
        or m.nq != 6
        or any(
            m.actuator_trnid[i, 0] != j.id or m.actuator_biasprm[i, 1] >= 0
            for i, j in zip(ids, joint, strict=True)
        )
    ):
        raise ValueError("Expected six Menagerie joint position actuators")
    d = mj.MjData(m)
    d.qpos[addr] = q[0]
    d.qvel[:] = 0
    sim = [q[0].copy()]
    contacts = []
    ticks = np.rint(t / m.opt.timestep).astype(int)
    for i, n in enumerate(np.diff(ticks)):
        d.ctrl[ids] = a[i]
        touched = False
        for _ in range(int(n)):
            mj.mj_step(m, d)
            touched |= d.ncon > 0
        if (
            not np.isfinite(d.qpos).all()
            or d.warning.number.any()
            or abs(d.time - t[i + 1]) > m.opt.timestep * 0.501
        ):
            raise RuntimeError(f"Simulation unstable at frame {i + 1}")
        contacts.append(touched)
        sim.append(d.qpos[addr].copy())
    lim = m.actuator_ctrlrange[ids]
    out = (
        ((a[:-1] < lim[:, 0]) | (a[:-1] > lim[:, 1]))
        & m.actuator_ctrllimited[ids].astype(bool)
    ).any(1)
    return np.array(sim), out, contacts


def xyz_mapper(settings, c):
    model = mj.MjModel.from_xml_path(str(settings / "skeleton.xml"))
    data = mj.MjData(model)
    addr = [model.joint(n).qposadr[0] for n in NAMES]
    offset = np.array(c["fit"]["mount_translation_m"])

    def xyz(rows):
        points = []
        for row in rows:
            data.qpos[addr] = row
            mj.mj_kinematics(model, data)
            jaw = data.body("moving_jaw_so101_v1")
            base = data.body("base")
            points.append(
                base.xmat.reshape(3, 3).T
                @ (jaw.xpos - base.xpos + jaw.xmat.reshape(3, 3) @ offset)
                * 1000
            )
        return np.array(points)

    return xyz


def plot(t, series):
    lo, hi = np.min(series), np.max(series)
    xy = []
    for y, color in zip(series, ["#8fa5bb", "#f7b34f", "#50e3cb"], strict=True):
        points = " ".join(
            f"{x:.1f},{v:.1f}"
            for x, v in zip(
                950 * t / t[-1], 120 - 108 * (y - lo) / max(hi - lo, 0.01), strict=True
            )
        )
        xy.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.9" points="{points}"/>'
        )
    return f'<svg viewBox="-5 0 960 135">{"".join(xy)}</svg><small>0 – {t[-1]:.2f} s · {lo:.1f} … {hi:.1f}°</small>'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--scene", type=Path)
    group.add_argument("--reduced", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = folder(args.dataset, tmp)
        settings = root / "settings"
        c = json.loads((settings / "calibration.json").read_text())
        xyz = xyz_mapper(settings, c)
        if args.reduced:
            label = "Ön test · İskelet + Menagerie servo parametreleri · Temas yok"
            m = reduced(settings)
        else:
            from .shadow_visual import find_model

            scene = find_model(args.scene)
            if not scene:
                raise SystemExit("Pass --scene PATH to robotstudio_so101/scene.xml")
            m = mj.MjModel.from_xml_path(str(scene.resolve()))
            label = "Yerel MuJoCo · " + scene.parent.name + "/" + scene.name
        files = sorted(root.glob("ep_*.jsonl"))
        if not files:
            raise ValueError("No d50/ep_*.jsonl logs")
        out = Path("local/dynamics") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True)
        report = [
            """<!doctype html><html lang="tr"><meta charset="utf-8"><title>SO-101 · Motor karşılaştırması</title>
<style>body{background:#0a141f;color:#dae9f4;font:16px/1.55 system-ui;max-width:1060px;margin:35px auto;padding:0 20px}h2,b{color:#50e3cb}section{background:#122332;padding:14px;margin:10px 0;border-radius:12px}svg{display:block;width:100%}small{color:#abc2d7}header{position:sticky;top:0;background:#0a141f;padding:10px}</style>
<h1>SO-101 · Motor referansı ve hareket</h1>""",
            html.escape(label),
            """<p>Her bölümün ilk encoder ölçümünden, sıfır hızla başlıyoruz. Sonraki ölçümler yalnızca karşılaştırma için kullanılıyor. Her referans bir sonraki ölçüme kadar sabit. Kayıttaki motor zamanı komut gönderim anına yaklaşık kabul edildi. D50 farkı aynı FK ile hesaplanan iki merkez arasındaki 3B mesafe. İlk kare hata hesabı dışında. Gerçek nesne ve yükler eklenmedi.</p>
<header><b>━ Encoder</b>　<span style="color:#f7b34f">━ MuJoCo</span>　<span style="color:#8fa5bb">━ Referans</span>　· Kalibre edilmiş eklem açıları</header>""",
        ]
        summary = {
            "model": label,
            "mujoco": mj.__version__,
            "dt": m.opt.timestep,
            "episodes": [],
        }
        moving = []
        errors = []
        direct = []
        for f in files:
            t, q, a = load_rows(f, c)
            sim, outside, contacts = replay(m, t, q, a)
            actual = xyz(q)
            predicted = xyz(sim)
            e = np.linalg.norm(predicted[1:] - actual[1:], axis=1)
            baseline = np.linalg.norm(xyz(a[:-1]) - actual[1:], axis=1)
            moving.extend(
                np.linalg.norm(np.diff(actual, axis=0), axis=1) / np.diff(t) > 100
            )
            errors.extend(e)
            direct.extend(baseline)
            mae = np.mean(abs(np.rad2deg(sim[1:] - q[1:])), axis=0)
            row = {
                "episode": f.stem,
                "frames": len(q),
                "duration_s": t[-1],
                "mae_deg": dict(zip(NAMES, mae.tolist(), strict=True)),
                "mean_mm": e.mean(),
                "median_mm": np.median(e),
                "p95_mm": np.percentile(e, 95),
                "direct_mean_mm": baseline.mean(),
                "outside": int(sum(outside)),
                "contact_intervals": int(sum(contacts)),
            }
            summary["episodes"].append(row)
            print(
                f"{f.stem}  {len(q)} frames  D50 mean {e.mean():.1f} mm  p95 {np.percentile(e, 95):.1f} mm  direct {baseline.mean():.1f} mm"
            )
            report.append(
                f"<h2>{f.stem} · {len(q)} kare</h2><p>D50 ortalama fark <b>{e.mean():.1f} mm</b> · P95 {np.percentile(e, 95):.1f} mm · Önceki referansı doğrudan FK’ya verirsek {baseline.mean():.1f} mm · Kontrol aralığı dışı {sum(outside)} adım · Temas {sum(contacts)} adım</p>"
            )
            for j, name in enumerate(NAMES):
                report.append(
                    f"<section>{name} · Ortalama mutlak fark {mae[j]:.2f}°"
                    + plot(t, np.rad2deg([a[:, j], sim[:, j], q[:, j]]))
                    + "</section>"
                )
            with (out / (f.stem + ".csv")).open("w", newline="") as fp:
                w = csv.writer(fp)
                w.writerow(
                    ["time_s", "D50_mm"]
                    + [
                        k + "_" + n + "_deg"
                        for k in ["measured", "reference", "sim"]
                        for n in NAMES
                    ]
                )
                w.writerows(
                    zip(t, ["", *e], *np.rad2deg(np.hstack([q, a, sim])).T, strict=True)
                )
        summary.update(
            mean_mm=float(np.mean(errors)),
            p95_mm=float(np.percentile(errors, 95)),
            direct_mean_mm=float(np.mean(direct)),
        )
        mask = np.asarray(moving)
        if mask.any():
            summary["moving_over_100_mm_s"] = {
                "steps": int(mask.sum()),
                "mean_mm": float(np.mean(np.asarray(errors)[mask])),
                "direct_mean_mm": float(np.mean(np.asarray(direct)[mask])),
            }
            report.insert(
                3,
                f"<p>D50 hızı 100 mm/s üzerinde olan {mask.sum()} adım · MuJoCo {np.mean(np.asarray(errors)[mask]):.1f} mm · Doğrudan FK {np.mean(np.asarray(direct)[mask]):.1f} mm</p>",
            )
        summary["direct_p95_mm"] = float(np.percentile(direct, 95))
        summary["outside_steps"] = sum(r["outside"] for r in summary["episodes"])
        report.insert(
            3,
            f"<h2>Tüm bölümler · {len(errors)} adım</h2>Ortalama {np.mean(errors):.1f} mm · P95 {np.percentile(errors, 95):.1f} mm · Doğrudan FK {np.mean(direct):.1f} mm",
        )
        (out / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8"
        )
        (out / "report.html").write_text("".join(report) + "</html>", encoding="utf8")
        print(
            "Outside ctrlrange:",
            summary["outside_steps"],
            "Moving:",
            summary.get("moving_over_100_mm_s"),
        )
        print("Report", (out / "report.html").resolve())
        print(
            "All: mean {:.2f} mm, p95 {:.2f} mm, direct {:.2f} mm".format(
                summary["mean_mm"], summary["p95_mm"], summary["direct_mean_mm"]
            )
        )


if __name__ == "__main__":
    main()
