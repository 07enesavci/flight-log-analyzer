"""ArduPilot DataFlash (.bin) yazıcı — sentetik test logları üretmek için.

Üretilen dosyalar pymavlink ``DFReader`` ve Mission Planner tarafından da okunabilir
standart DataFlash formatındadır.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from fla.parsers.dataflash import FMT_COLUMNS, FMT_FORMAT, FMT_ID, FMT_LEN, FORMAT_TYPES, HEAD1, HEAD2


class DataFlashWriter:
    """Mesaj formatlarını tanımlayıp kayıtları toplar, zamana göre sıralı yazar."""

    def __init__(self) -> None:
        self._formats: dict[str, tuple[int, str, list[str], np.dtype]] = {}
        self._next_id = 0x81
        self._chunks: list[tuple[np.ndarray, np.ndarray, int]] = []  # (time_us, rows uint8 2D, order)
        self._order = 0

    # ------------------------------------------------------------------ formatlar
    def add_format(self, name: str, fmt: str, columns: str | Sequence[str]) -> int:
        cols = columns.split(",") if isinstance(columns, str) else list(columns)
        if len(cols) != len(fmt):
            raise ValueError(f"{name}: format ({len(fmt)}) ve sütun ({len(cols)}) sayısı farklı")
        if len(name) > 4 or len(fmt) > 16 or len(",".join(cols)) > 64:
            raise ValueError(f"{name}: ad/format/sütun uzunluk sınırı aşıldı")
        if name in self._formats:
            return self._formats[name][0]
        type_id = self._next_id
        self._next_id += 1
        if type_id > 0xFF:
            raise ValueError("En fazla 127 mesaj tipi tanımlanabilir")
        dt = np.dtype(
            {
                "names": ["_h1", "_h2", "_id", *cols],
                "formats": ["u1", "u1", "u1", *[FORMAT_TYPES[c][0] for c in fmt]],
            }
        )
        if dt.itemsize > 255:
            raise ValueError(f"{name}: mesaj 255 bayttan uzun")
        self._formats[name] = (type_id, fmt, cols, dt)
        return type_id

    # ------------------------------------------------------------------ kayıtlar
    def add_records(
        self, name: str, values: Mapping[str, Any], n: int | None = None, at_us: Any = None
    ) -> None:
        """Bir mesaj tipine toplu kayıt ekler. ``values`` sütun → dizi/skaler.

        ``at_us``: zaman alanı olmayan mesajların (eski loglardaki EV/MODE gibi) dosyada hangi zamandaki
        kayıtların arasına yazılacağı (µs). Verilmezse dosyanın başına yazılırlar.
        """
        type_id, fmt, cols, dt = self._formats[name]
        if n is None:
            lens = [len(np.atleast_1d(v)) for v in values.values() if not isinstance(v, (str, bytes))]
            n = max(lens) if lens else 1
        rec = np.zeros(n, dtype=dt)
        rec["_h1"] = HEAD1
        rec["_h2"] = HEAD2
        rec["_id"] = type_id
        for ch, col in zip(fmt, cols, strict=True):
            if col not in values:
                continue
            v = values[col]
            _, scale = FORMAT_TYPES[ch]
            if ch in "nNZ":
                width = {"n": 4, "N": 16, "Z": 64}[ch]
                if isinstance(v, (str, bytes)):
                    v = [v] * n
                rec[col] = [(s.encode("latin-1") if isinstance(s, str) else s)[:width] for s in v]
            elif scale is not None:
                rec[col] = np.round(np.asarray(v, dtype=np.float64) / scale)
            else:
                rec[col] = np.asarray(v)
        time_col = "TimeUS" if "TimeUS" in cols else ("TimeMS" if "TimeMS" in cols else None)
        if time_col is None:
            t = (
                np.zeros(n, dtype=np.int64)
                if at_us is None
                else np.broadcast_to(np.asarray(at_us, np.int64), (n,))
            )
        else:
            t = rec[time_col].astype(np.int64) * (1000 if time_col == "TimeMS" else 1)
        rows = rec.view(np.uint8).reshape(n, dt.itemsize)
        self._chunks.append((t, rows, self._order))
        self._order += 1

    def add_record(self, name: str, at_us: Any = None, **values: Any) -> None:
        self.add_records(name, {k: [v] for k, v in values.items()}, n=1, at_us=at_us)

    # ------------------------------------------------------------------ yazma
    def _fmt_bytes(self) -> bytes:
        out = bytearray()

        def fmt_msg(type_id: int, length: int, name: str, fmt: str, cols: str) -> bytes:
            b = bytearray((HEAD1, HEAD2, FMT_ID, type_id, length))
            b += name.encode()[:4].ljust(4, b"\x00")
            b += fmt.encode()[:16].ljust(16, b"\x00")
            b += cols.encode()[:64].ljust(64, b"\x00")
            return bytes(b)

        out += fmt_msg(FMT_ID, FMT_LEN, "FMT", FMT_FORMAT, FMT_COLUMNS)
        for name, (type_id, fmt, cols, dt) in self._formats.items():
            out += fmt_msg(type_id, dt.itemsize, name, fmt, ",".join(cols))
        return bytes(out)

    def to_bytes(self) -> bytes:
        header = self._fmt_bytes()
        if not self._chunks:
            return header
        times = np.concatenate([c[0] for c in self._chunks])
        orders = np.concatenate([np.full(len(c[0]), c[2], dtype=np.int64) for c in self._chunks])
        seq = np.concatenate([np.arange(len(c[0]), dtype=np.int64) for c in self._chunks])
        rows: list[bytes] = []
        for _, r, _ in self._chunks:
            rows.extend(bytes(x) for x in r)
        order = np.lexsort((seq, orders, times))
        return header + b"".join(rows[i] for i in order)

    def write(self, path: str | Path, truncate_bytes: int = 0) -> Path:
        """Dosyaya yazar. ``truncate_bytes`` > 0 ise son baytları keser (ani güç kesintisi benzetimi)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_bytes()
        if truncate_bytes > 0:
            data = data[:-truncate_bytes]
        p.write_bytes(data)
        return p


# ArduPilot 4.x'e yakın standart mesaj formatları (sim tarafından kullanılır)
STANDARD_FORMATS: dict[str, tuple[str, str]] = {
    "PARM": ("QNf", "TimeUS,Name,Value"),
    "MSG": ("QZ", "TimeUS,Message"),
    "MODE": ("QMBB", "TimeUS,Mode,ModeNum,Rsn"),
    "ERR": ("QBB", "TimeUS,Subsys,ECode"),
    "EV": ("QB", "TimeUS,Id"),
    "ARM": ("QBIBB", "TimeUS,ArmState,ArmChecks,Forced,Method"),
    "VIBE": ("QBfffI", "TimeUS,IMU,VibeX,VibeY,VibeZ,Clip"),
    "BAT": ("QBfffffcf", "TimeUS,Inst,Volt,VoltR,Curr,CurrTot,EnrgTot,Temp,Res"),
    "GPS": ("QBBIHBcLLeffff", "TimeUS,I,Status,GMS,GWk,NSats,HDop,Lat,Lng,Alt,Spd,GCrs,VZ,Yaw"),
    "ATT": ("QccccCCCC", "TimeUS,DesRoll,Roll,DesPitch,Pitch,DesYaw,Yaw,ErrRP,ErrYaw"),
    "RCOU": ("QHHHHHHHH", "TimeUS,C1,C2,C3,C4,C5,C6,C7,C8"),
    "RCIN": ("QHHHHHHHH", "TimeUS,C1,C2,C3,C4,C5,C6,C7,C8"),
    "MAG": ("QBhhhhhhhhhBI", "TimeUS,I,MagX,MagY,MagZ,OfsX,OfsY,OfsZ,MOX,MOY,MOZ,Health,S"),
    "XKF4": ("QBcccccfffHBIHb", "TimeUS,C,SV,SP,SH,SM,SVT,errRP,OFN,OFE,FS,TS,SS,GPS,PI"),
    "POWR": ("QffHHB", "TimeUS,Vcc,VServo,Flags,AccFlags,Safety"),
    "BARO": ("QBffcfIffB", "TimeUS,I,Alt,Press,Temp,CRt,SMS,Offset,GndTemp,Health"),
    "CTUN": ("Qffffffeffff", "TimeUS,ThI,ABst,ThO,ThH,DAlt,Alt,BAlt,DSAlt,SAlt,DCRt,CRt"),
    "IMU": ("QBffffffIIfBB", "TimeUS,I,GyrX,GyrY,GyrZ,AccX,AccY,AccZ,EG,EA,T,GH,AH"),
    "CMD": ("QHHHffffLLfB", "TimeUS,CTot,CNum,CId,Prm1,Prm2,Prm3,Prm4,Lat,Lng,Alt,Frame"),
    "MAVC": ("QBBBBBHffffiifBB", "TimeUS,TS,TC,SS,SC,Fr,Cmd,P1,P2,P3,P4,X,Y,Z,Res,WL"),
}


def standard_writer(include: Sequence[str] | None = None) -> DataFlashWriter:
    """Standart ArduPilot formatları tanımlanmış bir yazıcı döndürür."""
    w = DataFlashWriter()
    for name, (fmt, cols) in STANDARD_FORMATS.items():
        if include is None or name in include:
            w.add_format(name, fmt, cols)
    return w
