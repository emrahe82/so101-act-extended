import html
import json
import webbrowser
import zipfile
from collections import Counter

from .engine import fit, geo, intrinsics, save
from .optics import MIN_OBS


def load(folder):
    return [json.loads(p.read_text()) for p in sorted(folder.glob("shot*.json"))]


def counts(rows):
    return Counter(int(i) for r in rows for i in r["corners_px"])


def missing(c):
    return {i: MIN_OBS - c[i] for i in geo if c[i] < MIN_OBS}


def warning(c):
    return ", ".join(f"ID {i} ({c[i]}/{MIN_OBS})" for i in missing(c))


def export(folder, show=True):
    rows = load(folder)
    c = counts(rows)
    result = None
    message = "Henüz kayıt yok."
    if missing(c):
        print("LOW COVERAGE:", warning(c), flush=True)
    if rows and max(c.values(), default=0) < MIN_OBS:
        message = "Hiçbir yüz 3 gözleme ulaşmadı. Ölçümler saklandı."
    elif rows:
        print("Fitting", len(rows), "poses...", flush=True)
        try:
            result = fit(rows)
            rep = result["report"]
            if not rep["success"]:
                raise ValueError("Çözücü yakınsamadı")
            result["face_status"] = {
                str(i): (
                    "reference"
                    if i == rep["anchor_id"]
                    else "optimized" if i in rep["free_ids"] else "nominal"
                )
                for i in geo
            }
            result["counts"] = dict(c)
            result["missing_observations"] = missing(c)
            result["min_observations"] = MIN_OBS
            save(folder / "candidate.json", result)
            message = f"Uyum RMS · {rep['train_px']:.3f} px"
        except Exception as ex:
            result = None
            message = "Çözüm alınamadı. Kayıtlar korundu. " + html.escape(str(ex))
    print(message)
    body = ""
    for i in geo:
        state = result["face_status"][str(i)] if result else "unknown"
        label = {
            "reference": "Sabit referans",
            "optimized": "Optimize edildi",
            "nominal": "Nominal CAD",
            "unknown": "Çözüm yok",
        }[state]
        color = "#ff807a" if c[i] < MIN_OBS else "#ffce79" if c[i] < 10 else "#70e8ca"
        body += f'<tr><td>ID {i}</td><td>{c[i]}</td><td style="color:{color}">{label}</td><td>{"Eksik" if c[i]<MIN_OBS else "Sınırlı" if c[i]<10 else ""}</td></tr>'
    a = Counter(len(r["aruco"]["corners_px"]) for r in rows)
    page = """<!doctype html><html lang="tr"><meta charset="utf-8"><title>D50 · Oturum raporu</title>
<style>body{background:#101927;color:#e9eef7;font:17px system-ui;max-width:850px;margin:4vh auto;padding:0 20px}table{width:100%;text-align:left;border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #344052}p,th{color:#abc0d6}b{color:#70e8ca}</style>"""
    page += f"<b>SO101 &nbsp; / &nbsp; D50 &nbsp; / &nbsp; RAW8</b><h1>{len(rows)} poz &nbsp; · &nbsp; {message}</h1>"
    if missing(c):
        page += f'<h2 style="color:#ff807a">Eksik gözlem · {len(missing(c))} yüz</h2><p style="color:#ffaba5">{warning(c)}</p>'
    else:
        page += "<b>11 yüzün tamamı en az 3 kez kaydedildi.</b>"
    page += (
        "<table><tr><th>Yüz</th><th>Gözlem</th><th>Geometri</th><th>Örnekleme</th></tr>"
        + body
        + "</table>"
    )
    page += "<p>3 gözlemden az olan yüzler CAD konumunda kalır. En sık görülen yüz koordinat sistemini sabitler. 10 gözlem görsel bir öneridir. RMS aynı pozlarda hesaplanan piksel hatasıdır.</p>"
    page += "<h3>ArUco görünürlüğü</h3>" + " &nbsp; · &nbsp; ".join(
        f"{i} etiket / {a[i]} poz" for i in range(4, -1, -1)
    )
    page += "<p>ArUco köşeleri ayrı kaydedildi. Masa geometrisi bu çözüme dahil edilmedi.</p></html>"
    report = folder / "rapor.html"
    report.write_text(page, encoding="utf8")
    with zipfile.ZipFile(folder.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.glob("shot*.json")):
            z.write(p, p.name)
        if result:
            z.write(folder / "candidate.json", "candidate.json")
        z.write(report, report.name)
        z.writestr(
            "settings.json",
            json.dumps(
                dict(
                    version="fresh1",
                    min_observations=MIN_OBS,
                    intrinsics=intrinsics,
                    format="RAW8",
                    size=[2048, 1536],
                    offset=[8, 4],
                    gamma=2.4,
                    brightness=0.90,
                    aruco="DICT_4X4_50",
                    side_mm=50,
                    frame="camera",
                )
            ),
        )
    print(folder.with_suffix(".zip"))
    if show:
        webbrowser.open(report.resolve().as_uri())
    return result
