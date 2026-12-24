"""Telemetri kaydı (.tlog) okuma: ``fla tlog`` denetimi ve ``fla live`` yeniden oynatması için ortak."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fla.parsers import ULOG_MAGIC, UnsupportedFormatError


def read_tlog(path: str | Path) -> Iterator[Any]:
    """Kayıttaki MAVLink mesajlarını sırayla üretir (zaman: ``msg._timestamp``, UTC saniye).

    ``mavutil.mavlink_connection`` kullanılmaz: dosyayı baştan indekslerken yarım kalmış son pakette
    (bağlantı veya kayıt kesildiğinde) AttributeError verir ve okuyucuyu dosya uzantısına göre seçer.
    """
    from pymavlink import mavutil

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Dosya bulunamadı: {p}")
    with p.open("rb") as fh:
        head = fh.read(16)
    if head.startswith((ULOG_MAGIC, b"\xa3\x95")):
        raise UnsupportedFormatError(
            f"{p.name}: Bu bir uçuş logu, telemetri kaydı (.tlog) değil. Uçuş analizi için: fla analyze {p.name}"
        )
    mavutil.set_dialect("ardupilotmega")
    conn = mavutil.mavlogfile(str(p), robust_parsing=True)
    try:
        while (msg := conn.recv_match()) is not None:
            if msg.get_type() != "BAD_DATA":
                yield msg
    finally:
        conn.close()
