"""FlightLog için Parquet önbelleği.

Aynı log ikinci kez açıldığında ayrıştırma atlanır. Önbellek anahtarı dosyanın
boyutu, değişiklik zamanı, baş/son 64 KB özeti ve ayrıştırıcı sürümünden
üretilir; dosya değişirse önbellek otomatik geçersiz olur.

Konum: ``FLA_CACHE_DIR`` ortam değişkeni, yoksa
Windows'ta ``%LOCALAPPDATA%\\fla\\cache``, Linux/macOS'ta ``$XDG_CACHE_HOME/fla``
(varsayılan ``~/.cache/fla``). Boyut ``FLA_CACHE_MAX_MB`` sınırını aşınca en uzun süredir
kullanılmayan loglar silinir.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from fla.models import FlightLog

log = logging.getLogger(__name__)

CACHE_VERSION = "10"
DEFAULT_MAX_MB = 2048.0
_ENTRY_RE = re.compile(r"[0-9a-f]{24}(\..*tmp)?")  # file_key() adı; yarım kalmışsa sonunda .tmp


def cache_dir() -> Path:
    env = os.environ.get("FLA_CACHE_DIR")
    if env:
        return Path(env)
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "fla" / "cache"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "fla"


def file_key(path: str | Path) -> str:
    p = Path(path)
    st = p.stat()
    h = hashlib.sha1()
    h.update(CACHE_VERSION.encode())
    h.update(str(st.st_size).encode())
    h.update(str(int(st.st_mtime_ns)).encode())
    with open(p, "rb") as fh:
        h.update(fh.read(65536))
        if st.st_size > 65536:
            fh.seek(max(0, st.st_size - 65536))
            h.update(fh.read(65536))
    return h.hexdigest()[:24]


def _dir_for(path: str | Path) -> Path:
    return cache_dir() / file_key(path)


def _json_default(o: Any) -> Any:
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return str(o)


def save(flight: FlightLog) -> Path | None:
    """FlightLog'u önbelleğe yazar. Hata olursa sessizce ``None`` döner (önbellek opsiyoneldir)."""
    tmp: Path | None = None
    try:
        d = _dir_for(flight.source_path)
        d.parent.mkdir(parents=True, exist_ok=True)
        # Her yazıcının geçici klasörü ayrıdır: aynı logu aynı anda açan iki süreç birbirinin kaydını bozmaz
        tmp = Path(tempfile.mkdtemp(prefix=f"{d.name}.", suffix=".tmp", dir=d.parent))
        tables = flight.available_tables()
        for name in tables:
            flight.table(name).to_parquet(tmp / f"{name}.parquet")  # type: ignore[union-attr]
        for i, m in enumerate(flight.extra_mags):
            m.to_parquet(tmp / f"extra_mag_{i}.parquet")
        meta = {
            "autopilot": flight.autopilot,
            "vehicle_type": flight.vehicle_type,
            "firmware_version": flight.firmware_version,
            "start_time_utc": flight.start_time_utc.isoformat()
            if flight.start_time_utc is not None
            else None,
            "duration_s": flight.duration_s,
            "board": flight.board,
            "events": flight.events,
            "messages": flight.messages,
            "params": flight.params,
            "param_changes": flight.param_changes,
            "commands": flight.commands,
            "motor_pwm_range": list(flight.motor_pwm_range),
            "meta": flight.meta,
            "tables": tables,
            "n_extra_mags": len(flight.extra_mags),
        }
        (tmp / "meta.json").write_text(json.dumps(meta, default=_json_default), encoding="utf-8")
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        tmp.rename(d)
        _drop_least_used(keep=d)
        return d
    except Exception as exc:  # pragma: no cover - disk dolu, izin yok vb.
        log.debug("Önbelleğe yazılamadı: %s", exc)
        return None
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)  # başarılı kayıtta klasör zaten taşınmıştır


def load(path: str | Path) -> FlightLog | None:
    """Önbellekte varsa FlightLog döndürür, yoksa ``None``."""
    try:
        d = _dir_for(path)
    except OSError:
        return None
    meta_file = d / "meta.json"
    if not meta_file.is_file():
        return None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        flight = FlightLog(
            source_path=str(path),
            autopilot=meta["autopilot"],
            vehicle_type=meta["vehicle_type"],
            firmware_version=meta.get("firmware_version"),
            start_time_utc=pd.Timestamp(meta["start_time_utc"]) if meta.get("start_time_utc") else None,
            duration_s=float(meta.get("duration_s", 0.0)),
            board=meta.get("board"),
        )
        for name in meta["tables"]:
            setattr(flight, name, pd.read_parquet(d / f"{name}.parquet"))
        flight.extra_mags = [
            pd.read_parquet(d / f"extra_mag_{i}.parquet") for i in range(int(meta.get("n_extra_mags", 0)))
        ]
        flight.events = meta.get("events", [])
        flight.messages = meta.get("messages", [])
        flight.params = meta.get("params", {})
        flight.param_changes = meta.get("param_changes", [])
        flight.commands = meta.get("commands", [])
        flight.motor_pwm_range = tuple(meta.get("motor_pwm_range", (1000.0, 2000.0)))
        flight.meta = dict(meta.get("meta", {}))
        flight.meta["from_cache"] = True
        with contextlib.suppress(OSError):
            os.utime(d)  # son kullanım zamanı
        return flight
    except Exception as exc:  # pragma: no cover - bozuk önbellek
        log.debug("Önbellek okunamadı (%s), yeniden ayrıştırılacak", exc)
        shutil.rmtree(d, ignore_errors=True)
        return None


def _entries() -> list[Path]:
    """Önbelleğe ait yollar: log kayıtları ve RAG vektörleri.

    Aynı klasörde ``fla ml train`` ile eğitilmiş modeller ya da (``FLA_CACHE_DIR`` ile seçilmişse) kullanıcının
    başka dosyaları bulunabilir; onlar önbellek değildir.
    """
    d = cache_dir()
    if not d.is_dir():
        return []
    return [p for p in d.iterdir() if p.is_dir() and _ENTRY_RE.fullmatch(p.name)] + list(d.glob("rag/*.npy"))


def _max_bytes() -> float:
    """``FLA_CACHE_MAX_MB``: önbellek sınırı (0 = sınırsız; yazım hatasında varsayılan)."""
    try:
        mb = float(os.environ.get("FLA_CACHE_MAX_MB") or DEFAULT_MAX_MB)
    except ValueError:
        mb = DEFAULT_MAX_MB
    return mb * 1e6 if mb > 0 else math.inf


def _drop_least_used(keep: Path) -> None:
    """Sınır aşıldıysa en uzun süredir açılmayan logların kayıtlarını siler; yeni kayıt (``keep``) kalır."""
    entries = []
    for p in _entries():
        with contextlib.suppress(OSError):  # başka bir süreç o sırada silmiş olabilir
            if p.is_dir():
                entries.append((p.stat().st_mtime, sum(f.stat().st_size for f in p.iterdir()), p))
    excess = sum(size for _, size, _ in entries) - _max_bytes()
    for _, size, p in sorted(entries):
        if excess <= 0:
            break
        if p != keep:
            shutil.rmtree(p, ignore_errors=True)
            excess -= size


def clear() -> int:
    """Önbelleği siler, silinen log kaydı sayısını döndürür."""
    n = 0
    for p in _entries():
        if p.suffix == ".npy":
            p.unlink(missing_ok=True)
        else:
            shutil.rmtree(p, ignore_errors=True)
            n += p.suffix != ".tmp"
    return n


def size_bytes() -> int:
    return sum(f.stat().st_size for p in _entries() for f in [p, *p.rglob("*")] if f.is_file())
