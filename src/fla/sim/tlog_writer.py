"""Sentetik telemetri logu (.tlog) yazıcısı: testler ve ``fla tlog`` denemeleri için.

Her kayıt, 8 baytlık büyük endian µs zaman damgası + ham MAVLink paketidir (Mission Planner/QGC biçimi).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class _Sink:
    def write(self, b: bytes) -> None:  # pymavlink paketlemesi bir dosya nesnesi bekler
        pass


@dataclass
class TlogWriter:
    t0_us: int = 1_700_000_000_000_000
    records: list[bytes] = field(default_factory=list)
    _links: dict[tuple[int, int, bool, bool], Any] = field(default_factory=dict)

    def _link(self, sysid: int, compid: int, signed: bool, v1: bool) -> Any:
        key = (sysid, compid, signed, v1)
        if key not in self._links:
            from pymavlink.dialects.v20 import ardupilotmega as mav2

            m = mav2.MAVLink(_Sink(), srcSystem=sysid, srcComponent=compid)
            if v1:
                m.WIRE_PROTOCOL_VERSION = "1.0"
            if signed:
                m.signing.secret_key = bytes(range(32))
                m.signing.link_id = 1
                m.signing.sign_outgoing = True
            self._links[key] = m
        return self._links[key]

    def add(self, t_s: float, msg_name: str, *, sysid: int, compid: int = 1, signed: bool = False,
            v1: bool = False, **fields: Any) -> None:  # fmt: skip
        """``msg_name`` (ör. "heartbeat", "command_long") mesajını ``t_s`` saniyesine ekler."""
        from pymavlink.dialects.v20 import ardupilotmega as mav2

        m = self._link(sysid, compid, signed, v1)
        cls = getattr(mav2, f"MAVLink_{msg_name.lower()}_message")
        names = cls.fieldnames
        msg = cls(*[fields.get(n, b"" if n.endswith("_id") and n.startswith("param") else 0) for n in names])
        buf = msg.pack(m, force_mavlink1=True) if v1 else msg.pack(m)
        self.records.append(struct.pack(">Q", self.t0_us + int(t_s * 1e6)) + bytes(buf))

    def raw(
        self, t_s: float, msgid: int, payload: bytes, crc_extra: int, *, sysid: int, compid: int = 1
    ) -> None:
        """pymavlink sözlüğünde olmayan bir mesajı MAVLink2 paketi olarak ekler (ör. PX4 ``ESC_STATUS``)."""
        from pymavlink.generator.mavcrc import x25crc

        body = payload.rstrip(b"\0") or b"\0"  # MAVLink2 sondaki sıfırları göndermez
        head = bytes([len(body), 0, 0, len(self.records) % 256, sysid, compid]) + msgid.to_bytes(3, "little")
        crc = x25crc(head + body + bytes([crc_extra])).crc
        buf = b"\xfd" + head + body + struct.pack("<H", crc)
        self.records.append(struct.pack(">Q", self.t0_us + int(t_s * 1e6)) + buf)

    def heartbeat(self, t_s: float, sysid: int, mav_type: int, compid: int = 1, **kw: Any) -> None:
        kw.setdefault("autopilot", 3 if mav_type != 6 else 8)
        self.add(t_s, "heartbeat", sysid=sysid, compid=compid, type=mav_type, mavlink_version=3, **kw)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_bytes(b"".join(sorted(self.records, key=lambda r: r[:8])))  # zaman sırası (sıralama kararlı)
        return p
