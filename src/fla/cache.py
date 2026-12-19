"""FlightLog için Parquet önbelleği.

Aynı log ikinci kez açıldığında ayrıştırma atlanır. Önbellek anahtarı dosya
yolu, boyutu, değişiklik zamanı, dosyanın baş/son 64 KB özeti ve ayrıştırıcı
sürümünden üretilir; dosya değişirse önbellek otomatik geçersiz olur.

Konum: ``FLA_CACHE_DIR`` ortam değişkeni, yoksa
Windows'ta ``%LOCALAPPDATA%\\fla\\cache``, Linux/macOS'ta ``$XDG_CACHE_HOME/fla``
(varsayılan ``~/.cache/fla``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from fla.models import TABLE_FIELDS, FlightLog

log = logging.getLogger(__name__)

CACHE_VERSION = "3"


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
    try:
        d = _dir_for(flight.source_path)
        tmp = d.with_suffix(".tmp")
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        for name in TABLE_FIELDS:
            df = flight.table(name)
            if df is not None:
                df.to_parquet(tmp / f"{name}.parquet")
        for i, m in enumerate(flight.extra_mags):
            m.to_parquet(tmp / f"extra_mag_{i}.parquet")
        meta = {
            "autopilot": flight.autopilot,
            "vehicle_type": flight.vehicle_type,
            "firmware_version": flight.firmware_version,
            "start_time_utc": flight.start_time_utc.isoformat() if flight.start_time_utc is not None else None,
            "duration_s": flight.duration_s,
            "board": flight.board,
            "events": flight.events,
            "messages": flight.messages,
            "params": flight.params,
            "param_changes": flight.param_changes,
            "commands": flight.commands,
            "motor_pwm_range": list(flight.motor_pwm_range),
            "meta": flight.meta,
            "n_extra_mags": len(flight.extra_mags),
        }
        (tmp / "meta.json").write_text(json.dumps(meta, default=_json_default), encoding="utf-8")
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        tmp.rename(d)
        return d
    except Exception as exc:  # pragma: no cover - disk dolu, izin yok vb.
        log.debug("Önbelleğe yazılamadı: %s", exc)
        return None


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
        for name in TABLE_FIELDS:
            f = d / f"{name}.parquet"
            if f.is_file():
                setattr(flight, name, pd.read_parquet(f))
        flight.extra_mags = [
            pd.read_parquet(d / f"extra_mag_{i}.parquet") for i in range(int(meta.get("n_extra_mags", 0)))
        ]
        flight.events = meta.get("events", [])
        flight.messages = meta.get("messages", [])
        flight.params = meta.get("params", {})
        flight.param_changes = meta.get("param_changes", [])
        flight.commands = meta.get("commands", [])
        flight.motor_pwm_range = tuple(meta.get("motor_pwm_range", (1000.0, 2000.0)))  # type: ignore[assignment]
        flight.meta = dict(meta.get("meta", {}))
        flight.meta["from_cache"] = True
        return flight
    except Exception as exc:  # pragma: no cover - bozuk önbellek
        log.debug("Önbellek okunamadı (%s), yeniden ayrıştırılacak", exc)
        shutil.rmtree(d, ignore_errors=True)
        return None


def clear() -> int:
    """Tüm önbelleği siler, silinen kayıt sayısını döndürür."""
    d = cache_dir()
    if not d.exists():
        return 0
    n = sum(1 for p in d.iterdir() if p.is_dir())
    shutil.rmtree(d, ignore_errors=True)
    return n


def size_bytes() -> int:
    d = cache_dir()
    if not d.exists():
        return 0
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
