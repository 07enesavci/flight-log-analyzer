"""PX4 Flight Review'dan etiketli gerçek uçuş logları indirir (doğrulama ve ML eğitimi için).

Logları ``<grup>_<log_id>.ulg`` adıyla indirir. Dört grup vardır:

* ``normal``    — pilotun "good/great" diye puanladığı, hata etiketi olmayan quadrotor uçuşları
* ``vibration`` — "Vibration" (2) hata etiketi verilmiş uçuşlar
* ``sensor``    — "Sensor error" (4) hata etiketi verilmiş uçuşlar
* ``crash``     — "crash_sw_hw" / "crash_pilot" puanlı uçuşlar

Hangi logların indirileceği ``--set`` ile seçilir:

* ``ayar``      — eşiklerin ayarlandığı ve hazır ML modelinin eğitildiği sabit liste (``px4_log_sets.json``)
* ``dogrulama``, ``dogrulama2`` — ayarda hiç kullanılmamış iki sabit liste; README'deki sonuçlar bunlarla ölçülür
* ``rastgele``  — Flight Review'ın herkese açık listesinden (``/dbinfo``) ``--seed`` ile yeni seçim. Liste her gün
  büyüdüğü için aynı tohum ileride başka loglar seçer.

İndirmeler yarıda kalırsa betiği yeniden çalıştırın: inmiş dosyalar atlanır, yarım dosyalar kaldığı yerden
devam eder.

Loglar onları yükleyen kişilere aittir. Yerel doğrulama için kullanın, depoya eklemeyin.

Örnek::

    python scripts/fetch_px4_logs.py --set dogrulama --out real_logs/dogrulama
    python scripts/real_log_benchmark.py real_logs/dogrulama
    python scripts/fetch_px4_logs.py --set rastgele --seed 7 --normal 50 --crash 20 --out real_logs/yeni
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

DBINFO_URL = "https://review.px4.io/dbinfo"
LOG_URL = "https://cdn.logs.px4.io/{}.ulg"
SETS_FILE = Path(__file__).with_name("px4_log_sets.json")
UA = {"User-Agent": "flight-log-analyzer (validation script)"}


def with_retry(label: str, action: Callable[[], object], retries: int = 6) -> bool:
    for attempt in range(retries):
        try:
            action()
            return True
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404, 410):  # yükleyen kişi logu silmiş
                print(f"  bulunamadı, atlandı: {label} (HTTP {exc.code})", file=sys.stderr)
                return False
            time.sleep(5)
        except Exception as exc:  # ağ hatası: kaldığı yerden yeniden dene
            print(f"  yeniden deneniyor ({attempt + 1}/{retries}) {label}: {exc}", file=sys.stderr)
            time.sleep(5)
    return False


def log_sets() -> dict[str, dict[str, list[str]]]:
    """Sabit log listeleri: set adı → grup → Flight Review log kimlikleri."""
    return dict(json.loads(SETS_FILE.read_text(encoding="utf-8")))


def fetch_dbinfo(cache: Path) -> list[dict[str, Any]]:
    """dbinfo listesini indirir (bir kez; sonra önbellekten okunur)."""

    def fetch() -> None:
        req = urllib.request.Request(DBINFO_URL, headers={**UA, "Accept-Encoding": "gzip"})
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read()
        if data[:2] != b"\x1f\x8b":
            data = gzip.compress(data)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)

    if not cache.exists():
        print(f"dbinfo indiriliyor: {DBINFO_URL} (≈35 MB sıkıştırılmış, bir kez)")
        if not with_retry("dbinfo", fetch):
            sys.exit("dbinfo indirilemedi.")
    with gzip.open(cache, "rt", encoding="utf-8") as f:
        return list(json.load(f))


def select(db: list[dict[str, Any]], counts: dict[str, int], seed: int) -> dict[str, list[dict[str, Any]]]:
    quad = [r for r in db if r.get("mav_type") == "Quadrotor" and r.get("download_url")]

    def dur(r: dict[str, Any], lo: float, hi: float) -> bool:
        return lo <= float(r.get("duration_s") or 0) <= hi

    groups = {
        "normal": [
            r
            for r in quad
            if r.get("rating") in ("good", "great") and not r.get("error_labels") and dur(r, 90, 400)
        ],
        "vibration": [r for r in quad if 2 in (r.get("error_labels") or []) and dur(r, 20, 600)],
        "sensor": [
            r
            for r in quad
            if 4 in (r.get("error_labels") or []) and 2 not in r["error_labels"] and dur(r, 20, 600)
        ],
        "crash": [r for r in quad if str(r.get("rating", "")).startswith("crash") and dur(r, 15, 600)],
    }
    rng = random.Random(seed)
    out = {}
    for g, rows in groups.items():
        rows = sorted(rows, key=lambda r: r["log_id"])
        n = min(counts.get(g, 0), len(rows))
        out[g] = rng.sample(rows, n) if n else []
        print(f"{g:10s}: {len(rows):6d} aday, {n} seçildi")
    return out


def download(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    part = dest.with_suffix(dest.suffix + ".part")

    def fetch() -> None:
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={**UA, **({"Range": f"bytes={have}-"} if have else {})})
        with urllib.request.urlopen(req, timeout=120) as r:
            mode = "ab" if have and r.status == 206 else "wb"
            with open(part, mode) as f:
                while chunk := r.read(1 << 16):
                    f.write(chunk)
        part.replace(dest)

    return with_retry(dest.name, fetch)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path("real_logs/px4"))
    ap.add_argument("--set", choices=(*log_sets(), "rastgele"), default="ayar", dest="log_set")
    counts = {"normal": 30, "vibration": 12, "sensor": 8, "crash": 10}
    for group, n in counts.items():
        ap.add_argument(f"--{group}", type=int, help=f"rastgele seçimde log sayısı (varsayılan {n})")
    ap.add_argument("--seed", type=int, help="rastgele seçimin tohumu (varsayılan 0)")
    ap.add_argument("--jobs", type=int, default=8, help="paralel indirme sayısı")
    ap.add_argument("--dry-run", action="store_true", help="yalnızca seçimi göster, indirme")
    a = ap.parse_args(argv)
    given = {k: v for k in (*counts, "seed") if (v := getattr(a, k)) is not None}
    if given and a.log_set != "rastgele":
        ap.error(f"{', '.join(f'--{k}' for k in given)} yalnızca --set rastgele ile kullanılır")

    if a.log_set == "rastgele":
        db = fetch_dbinfo(a.out / "dbinfo.json.gz")
        chosen = select(db, {g: given.get(g, n) for g, n in counts.items()}, given.get("seed", 0))
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "selection.json").write_text(
            json.dumps(chosen, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        sel = {g: [str(r["log_id"]) for r in rows] for g, rows in chosen.items()}
    else:
        sel = log_sets()[a.log_set]
        print(", ".join(f"{g}: {len(ids)}" for g, ids in sel.items()))
    if a.dry_run:
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(LOG_URL.format(i), a.out / f"{g}_{i}.ulg") for g, ids in sel.items() for i in ids]
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        ok = list(ex.map(lambda j: download(*j), jobs))
    print(f"{sum(ok)}/{len(ok)} log indirildi → {a.out}")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
