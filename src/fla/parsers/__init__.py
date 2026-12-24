"""Log okuyucular: format tespiti ve doğru ayrıştırıcıyı seçme."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from fla.models import FlightLog
from fla.parsers.unknown import drop_infinite

log = logging.getLogger(__name__)

ULOG_MAGIC = b"ULog\x01\x12\x35"


class UnsupportedFormatError(ValueError):
    """Desteklenmeyen veya tanınmayan log formatı."""


class DamagedLogError(ValueError):
    """Ayrıştırıcının öngörmediği biçimde bozuk log."""


def detect_format(path: str | Path) -> str:
    """Dosyanın içeriğine bakarak formatı döndürür: ``ardupilot``, ``ardupilot_text`` veya ``px4``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Dosya bulunamadı: {p}")
    with open(p, "rb") as fh:
        head = fh.read(4096)
    if not head:
        raise UnsupportedFormatError(f"Dosya boş: {p.name}")
    if head.startswith(ULOG_MAGIC):
        return "px4"
    if b"\xa3\x95\x80" in head:
        return "ardupilot"
    text_head = head.lstrip()
    if text_head.startswith(b"FMT,") or b"\nFMT," in head[:512]:
        return "ardupilot_text"
    if head[:1] == b"\xfe" or head[8:9] in (b"\xfe", b"\xfd"):
        raise UnsupportedFormatError(
            f"{p.name}: Bu bir telemetri (.tlog) dosyası gibi görünüyor. "
            "Uçuş analizi için aracın SD kartındaki DataFlash (.bin) veya ULog (.ulg) dosyasını kullanın. "
            "Telemetri bağlantısının güvenlik denetimi için: fla tlog dosya.tlog"
        )
    raise UnsupportedFormatError(
        f"{p.name}: Tanınmayan log formatı. Desteklenen: ArduPilot .bin/.log, PX4 .ulg"
    )


def load_log(path: str | Path, use_cache: bool = True, keep_raw: bool = False) -> FlightLog:
    """Log dosyasını okuyup :class:`FlightLog` döndürür (önbellek destekli)."""
    from fla import cache

    path = str(path)
    fmt = detect_format(path)
    if use_cache and not keep_raw:
        cached = cache.load(path)
        if cached is not None:
            return cached
    t0 = time.perf_counter()
    try:
        if fmt in ("ardupilot", "ardupilot_text"):
            from fla.parsers.ardupilot import parse_ardupilot

            flight = parse_ardupilot(path, keep_raw=keep_raw)
        else:
            from fla.parsers.px4 import parse_px4

            flight = parse_px4(path, keep_raw=keep_raw)
        drop_infinite(flight)
    except (OSError, ValueError, ImportError, MemoryError):
        raise
    except Exception as exc:  # her arayüz (CLI, API, web) bunu okunamayan dosya olarak açıklayabilsin
        log.debug("%s ayrıştırılamadı", path, exc_info=True)
        raise DamagedLogError(
            f"{Path(path).name}: dosya bozuk veya beklenmeyen yapıda ({type(exc).__name__}: {exc})"
        ) from exc
    flight.meta["parse_s"] = round(time.perf_counter() - t0, 3)
    flight.meta["format"] = fmt
    if use_cache and not keep_raw:
        cache.save(flight)
    return flight


__all__ = ["DamagedLogError", "UnsupportedFormatError", "detect_format", "load_log"]
