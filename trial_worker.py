"""Унікалізація роликів, що залетіли, для Trial Reels.

Бере з дашборду чергу (розділ «Trial Reels» фабрики), для кожного ролика робить N варіантів і завантажує їх назад.
Кожен варіант відрізняється: кроп 2–5 % і масштаб назад, швидкість ±3 %, легка корекція кольору й відтінку,
слабкий шум, зсув старту на частку секунди, за бажанням — дзеркало. Метадані (камера, дата, енкодер) стираються.
Публікує варіанти вже сама фабрика через Upload-Post у режимі Trial Reels.

  python trial_worker.py --once                 # обробити чергу дашборду (DASHBOARD_URL, DASHBOARD_TOKEN)
  python trial_worker.py --file in.mp4 -n 3     # локальний тест: варіанти поруч із файлом

Залежності: pip install requests imageio-ffmpeg
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import requests

PUBLIC_LOG = os.environ.get("GITHUB_ACTIONS") == "true"


def ffmpeg_bin() -> str:
    cands = [os.environ.get("FFMPEG_BINARY"), shutil.which("ffmpeg")]
    try:
        import imageio_ffmpeg
        cands.insert(1, imageio_ffmpeg.get_ffmpeg_exe())
    except ImportError:
        pass
    for c in cands:
        if c and Path(c).exists() or (c and shutil.which(c)):
            return c
    raise RuntimeError("Немає ffmpeg — встанови його або imageio-ffmpeg.")


def probe(ff: str, src: Path) -> tuple[int, int, bool]:
    """Ширина, висота й чи є звук — з виводу ffmpeg -i (ffprobe є не скрізь)."""
    p = subprocess.run([ff, "-hide_banner", "-i", str(src)], capture_output=True, text=True, errors="replace")
    import re
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", p.stderr)
    if not m:
        raise RuntimeError("Не вдалося прочитати розмір відео.")
    return int(m.group(1)), int(m.group(2)), "Audio:" in p.stderr


def variant_params(seed: int, allow_mirror: bool) -> dict:
    rnd = random.Random(seed)
    return {
        "seed": seed,
        "mirror": allow_mirror and rnd.random() < 0.5,
        "crop": round(rnd.uniform(0.02, 0.05), 3),          # частка, що зрізається з кожного боку
        "crop_dx": round(rnd.uniform(-1, 1), 2),            # куди зміщено кадр у межах кропу
        "crop_dy": round(rnd.uniform(-1, 1), 2),
        "speed": round(rnd.uniform(0.97, 1.03), 3),
        "brightness": round(rnd.uniform(-0.03, 0.03), 3),
        "contrast": round(rnd.uniform(0.97, 1.05), 3),
        "saturation": round(rnd.uniform(0.94, 1.08), 3),
        "hue": round(rnd.uniform(-4, 4), 1),
        "noise": rnd.choice([0, 2, 3]),
        "trim": round(rnd.uniform(0.0, 0.25), 2),
    }


def make_variant(ff: str, src: Path, dst: Path, p: dict) -> None:
    w, h, audio = probe(ff, src)
    w -= w % 2
    h -= h % 2
    c = p["crop"]
    cw, ch = int(w * (1 - 2 * c)) // 2 * 2, int(h * (1 - 2 * c)) // 2 * 2
    x = int((w - cw) / 2 * (1 + p["crop_dx"]))
    y = int((h - ch) / 2 * (1 + p["crop_dy"]))
    vf = [f"crop={cw}:{ch}:{max(0, min(w - cw, x))}:{max(0, min(h - ch, y))}", f"scale={w}:{h}:flags=lanczos"]
    if p["mirror"]:
        vf.append("hflip")
    vf.append(f"eq=brightness={p['brightness']}:contrast={p['contrast']}:saturation={p['saturation']}")
    vf.append(f"hue=h={p['hue']}")
    if p["noise"]:
        vf.append(f"noise=alls={p['noise']}:allf=t")
    vf.append(f"setpts=PTS/{p['speed']}")
    vf.append("format=yuv420p")
    cmd = [ff, "-hide_banner", "-loglevel", "error", "-y", "-ss", str(p["trim"]), "-i", str(src),
           "-vf", ",".join(vf)]
    if audio:
        cmd += ["-af", f"atempo={p['speed']}", "-c:a", "aac", "-b:a", "128k"]
    else:
        cmd += ["-an"]
    # Стираємо метадані контейнера й потоків, розділи й мітки енкодера.
    cmd += ["-map_metadata", "-1", "-map_chapters", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact",
            "-flags:a", "+bitexact", "-metadata", "encoder=", "-c:v", "libx264", "-preset", "medium",
            "-crf", str(19 + p["seed"] % 3), "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True)


class Dashboard:
    def __init__(self, url: str, token: str):
        self.base = url.rstrip("/") + "/api/index.php"
        # Фаєрвол хостингу відповідає 447 на стандартний User-Agent python-requests.
        self.h = {"X-Api-Token": token, "User-Agent": "insta-viral-render/1.0"}

    def _check(self, r: requests.Response) -> dict:
        try:
            data = r.json()
        except ValueError:
            raise RuntimeError(f"Дашборд відповів {r.status_code} не JSON")
        if not data.get("ok"):
            raise RuntimeError(data.get("error") or f"HTTP {r.status_code}")
        return data

    def queue(self) -> list[dict]:
        return self._check(requests.get(self.base, params={"action": "trial_queue"}, headers=self.h, timeout=30))["jobs"]

    def status(self, job_id: int, status: str, error: str = "") -> None:
        self._check(requests.post(self.base, params={"action": "trial_status"}, headers=self.h, timeout=30,
                                  json={"id": job_id, "status": status, "error": error[:900]}))

    def download(self, job: dict, dest: Path) -> None:
        with requests.get(self.base, params={"action": "trial_source", "id": job["id"]}, headers=self.h, stream=True, timeout=300) as r:
            if r.status_code != 200 or "json" in r.headers.get("Content-Type", ""):
                raise RuntimeError(f"Не вдалося завантажити ролик (HTTP {r.status_code}).")
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 16):
                    f.write(chunk)

    def upload(self, job_id: int, n: int, params: dict, path: Path) -> None:
        with open(path, "rb") as f:
            self._check(requests.post(self.base, params={"action": "trial_upload"}, headers=self.h, timeout=600,
                                      data={"job_id": job_id, "n": n, "params": json.dumps(params)},
                                      files={"file": (f"variant_{n}.mp4", f, "video/mp4")}))


def process_queue(dash: Dashboard) -> int:
    ff = ffmpeg_bin()
    done = 0
    for job in dash.queue():
        jid = int(job["id"])
        print(f"Trial #{jid}: {job['variants']} варіантів")
        try:
            dash.status(jid, "processing")
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / "src.mp4"
                dash.download(job, src)
                for n in range(1, int(job["variants"]) + 1):
                    p = variant_params(jid * 1000 + n, bool(job.get("allow_mirror")))
                    out = Path(tmp) / f"v{n}.mp4"
                    make_variant(ff, src, out, p)
                    dash.upload(jid, n, p, out)
                    print(f"  варіант {n} готовий")
            dash.status(jid, "ready")
            done += 1
        except Exception as e:  # noqa: BLE001
            msg = type(e).__name__ if PUBLIC_LOG else str(e)
            print(f"  помилка: {msg}", file=sys.stderr)
            try:
                dash.status(jid, "error", str(e))
            except Exception:  # noqa: BLE001
                pass
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true", help="обробити чергу дашборду")
    ap.add_argument("--file", type=Path, help="локальний тест на файлі")
    ap.add_argument("-n", type=int, default=3, help="скільки варіантів для --file")
    ap.add_argument("--mirror", action="store_true", help="дозволити дзеркало (лише для роликів без тексту в кадрі)")
    a = ap.parse_args()
    if a.file:
        ff = ffmpeg_bin()
        for n in range(1, a.n + 1):
            p = variant_params(n, a.mirror)
            out = a.file.with_name(f"{a.file.stem}_trial{n}.mp4")
            make_variant(ff, a.file, out, p)
            print(out, json.dumps(p))
        return
    url, token = os.environ.get("DASHBOARD_URL"), os.environ.get("DASHBOARD_TOKEN")
    if not (url and token):
        sys.exit("Потрібні DASHBOARD_URL і DASHBOARD_TOKEN.")
    print(f"Trial Reels: оброблено {process_queue(Dashboard(url, token))}")


if __name__ == "__main__":
    main()
