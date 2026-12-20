"""Hızlı, numpy tabanlı ArduPilot DataFlash (.bin) okuyucu.

pymavlink'in ``DFReader``'ı mesajları tek tek Python nesnesine çevirdiği için
büyük loglarda yavaştır. Bu modül dosyayı bir kez tarayıp her mesaj tipinin
konumlarını (offset) toplar, ardından her tipi tek seferde numpy yapılandırılmış
dizisi olarak çözer. Bozuk/yarım kalmış loglarda bir sonraki geçerli başlığa
atlayarak (resync) devam eder.

Format referansı: https://ardupilot.org/dev/docs/code-overview-adding-a-new-log-message.html
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

HEAD1 = 0xA3
HEAD2 = 0x95
FMT_ID = 0x80
FMT_LEN = 89  # 3 (başlık) + 1 + 1 + 4 + 16 + 64
FMT_FORMAT = "BBnNZ"
FMT_COLUMNS = "Type,Length,Name,Format,Columns"

# DataFlash format karakteri → (numpy dtype, ölçek)
FORMAT_TYPES: dict[str, tuple[str, float | None]] = {
    "a": ("(32,)<i2", None),
    "b": ("i1", None),
    "B": ("u1", None),
    "h": ("<i2", None),
    "H": ("<u2", None),
    "i": ("<i4", None),
    "I": ("<u4", None),
    "f": ("<f4", None),
    "d": ("<f8", None),
    "n": ("S4", None),
    "N": ("S16", None),
    "Z": ("S64", None),
    "c": ("<i2", 0.01),
    "C": ("<u2", 0.01),
    "e": ("<i4", 0.01),
    "E": ("<u4", 0.01),
    "L": ("<i4", 1e-7),
    "M": ("u1", None),
    "q": ("<i8", None),
    "Q": ("<u8", None),
}


class DataFlashError(ValueError):
    """Dosya geçerli bir DataFlash logu değil."""


@dataclass
class MessageFormat:
    type_id: int
    length: int
    name: str
    fmt: str
    columns: list[str]

    def dtype(self) -> np.dtype:
        names: list[str] = []
        formats: list[str] = []
        seen: dict[str, int] = {}
        for ch, col in zip(self.fmt, self.columns, strict=False):
            if ch not in FORMAT_TYPES:
                raise DataFlashError(f"{self.name}: bilinmeyen format karakteri {ch!r}")
            col = col or f"f{len(names)}"
            if col in seen:  # aynı isimli sütunlar (nadiren) → sonek ekle
                seen[col] += 1
                col = f"{col}_{seen[col]}"
            else:
                seen[col] = 0
            names.append(col)
            formats.append(FORMAT_TYPES[ch][0])
        return np.dtype({"names": names, "formats": formats})

    def payload_size(self) -> int:
        return int(self.dtype().itemsize)


@dataclass
class DataFlashLog:
    """Çözümlenmiş DataFlash logu: mesaj tipi adı → DataFrame."""

    path: str
    formats: dict[str, MessageFormat] = field(default_factory=dict)
    offsets: dict[int, np.ndarray] = field(default_factory=dict)
    _time_ref: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)
    bad_bytes: int = 0
    truncated: bool = False
    _buf: np.ndarray | None = None
    _cache: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def message_types(self) -> list[str]:
        by_id = {f.type_id: f.name for f in self.formats.values()}
        return sorted(
            by_id[i] for i, offs in self.offsets.items() if i in by_id and len(offs) and i != FMT_ID
        )

    def counts(self) -> dict[str, int]:
        by_id = {f.type_id: f.name for f in self.formats.values()}
        return {by_id[i]: len(o) for i, o in self.offsets.items() if i in by_id and i != FMT_ID}

    def has(self, name: str) -> bool:
        fmt = self.formats.get(name)
        return fmt is not None and len(self.offsets.get(fmt.type_id, ())) > 0

    def estimate_time_us(self, name: str) -> np.ndarray | None:
        """Zaman alanı olmayan mesajlar (eski loglarda EV, MODE, MSG, ERR) için zaman tahmini (µs).

        Her kayda, dosyada kendisinden önce gelen en yakın zaman damgalı kaydın zamanı verilir
        (pymavlink de böyle yapar). Referans olarak en çok kaydı olan zaman damgalı tip kullanılır.
        """
        fmt = self.formats.get(name)
        offs = self.offsets.get(fmt.type_id) if fmt is not None else None
        if offs is None or len(offs) == 0:
            return None
        if self._time_ref is None:
            best: tuple[int, str, str] | None = None
            for n, f in self.formats.items():
                col = "TimeUS" if "TimeUS" in f.columns else "TimeMS" if "TimeMS" in f.columns else None
                # eski GPS'te TimeMS GPS hafta zamanıdır, açılış zamanı değil
                if col is None or n.startswith("GPS"):
                    continue
                cnt = len(self.offsets.get(f.type_id, ()))
                if cnt and (best is None or cnt > best[0]):
                    best = (cnt, n, col)
            if best is None:
                self._time_ref = (np.zeros(0, dtype=np.int64), np.zeros(0))
            else:
                _, n, col = best
                ref = self.get(n)
                assert ref is not None
                t_us = ref[col].to_numpy(dtype=np.float64) * (1.0 if col == "TimeUS" else 1000.0)
                ref_offs = self.offsets[self.formats[n].type_id]
                order = np.argsort(ref_offs, kind="stable")
                self._time_ref = (ref_offs[order], t_us[order])
        r_offs, r_t = self._time_ref
        if len(r_offs) == 0:
            return None
        i = np.searchsorted(r_offs, offs, side="right") - 1
        return np.asarray(r_t[np.clip(i, 0, len(r_t) - 1)], dtype=np.float64)

    def get(self, name: str) -> pd.DataFrame | None:
        """Mesaj tipini DataFrame olarak döndürür (ölçekler uygulanmış, metinler str)."""
        if name in self._cache:
            return self._cache[name]
        fmt = self.formats.get(name)
        if fmt is None or self._buf is None:
            return None
        offs = self.offsets.get(fmt.type_id)
        if offs is None or len(offs) == 0:
            return None
        dt = fmt.dtype()
        size = dt.itemsize
        if size + 3 > fmt.length:
            raise DataFlashError(f"{name}: format uzunluğu ({fmt.length}) alanlardan ({size + 3}) kısa")
        idx = offs[:, None] + (3 + np.arange(size))[None, :]
        rows = self._buf[idx]  # (k, size) uint8, bitişik kopya
        rec = rows.view(dt).reshape(-1)
        data: dict[str, np.ndarray] = {}
        for ch, col in zip(fmt.fmt, dt.names or (), strict=False):
            arr = rec[col]
            _, scale = FORMAT_TYPES[ch]
            if ch in "nNZ":
                data[col] = np.array([_decode(b) for b in arr], dtype=object)
            elif ch == "a":
                data[col] = list(arr)  # type: ignore[assignment]
            elif scale is not None:
                data[col] = arr.astype(np.float64) * scale
            else:
                data[col] = arr
        df = pd.DataFrame(data)
        self._cache[name] = df
        return df

    def iter_frames(self, names: Iterable[str]) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        for n in names:
            df = self.get(n)
            if df is not None:
                out[n] = df
        return out


def _decode(b: bytes) -> str:
    return b.split(b"\x00", 1)[0].decode("latin-1", errors="replace").strip()


def _parse_fmt(buf: bytes, pos: int) -> MessageFormat:
    type_id = buf[pos + 3]
    length = buf[pos + 4]
    name = _decode(buf[pos + 5 : pos + 9])
    fmt = _decode(buf[pos + 9 : pos + 25])
    cols = _decode(buf[pos + 25 : pos + 89])
    return MessageFormat(type_id, length, name, fmt, [c.strip() for c in cols.split(",")] if cols else [])


def read_dataflash(path: str | Path, data: bytes | None = None) -> DataFlashLog:
    """DataFlash dosyasını tarar. Mesajlar ``DataFlashLog.get(name)`` ile tembel (lazy) çözülür."""
    path = str(path)
    if data is None:
        with open(path, "rb") as fh:
            data = fh.read()
    n = len(data)
    if n < 3:
        raise DataFlashError("Dosya boş veya çok kısa")
    first = data.find(bytes((HEAD1, HEAD2, FMT_ID)))
    if first < 0 or first > 4096:
        raise DataFlashError("DataFlash başlığı (FMT mesajı) bulunamadı — dosya .bin logu değil")

    lengths: dict[int, int] = {FMT_ID: FMT_LEN}
    formats_by_id: dict[int, MessageFormat] = {
        FMT_ID: MessageFormat(FMT_ID, FMT_LEN, "FMT", FMT_FORMAT, FMT_COLUMNS.split(","))
    }
    offsets: dict[int, list[int]] = {}
    bad = first
    truncated = False
    pos = first
    head = bytes((HEAD1, HEAD2))
    find = data.find
    while pos + 3 <= n:
        if data[pos] != HEAD1 or data[pos + 1] != HEAD2:
            nxt = find(head, pos + 1)
            if nxt < 0:
                bad += n - pos
                break
            bad += nxt - pos
            pos = nxt
            continue
        mid = data[pos + 2]
        length = lengths.get(mid)
        if length is None or length < 3:
            # bilinmeyen tip → bozuk veri; bir sonraki başlığa atla
            nxt = find(head, pos + 1)
            if nxt < 0:
                bad += n - pos
                break
            bad += nxt - pos
            pos = nxt
            continue
        if pos + length > n:
            truncated = True
            bad += n - pos
            break
        if mid == FMT_ID:
            try:
                mf = _parse_fmt(data, pos)
                if mf.type_id != FMT_ID and mf.length >= 3 and mf.name:
                    lengths[mf.type_id] = mf.length
                    formats_by_id[mf.type_id] = mf
            except Exception:  # pragma: no cover - bozuk FMT
                pass
        lst = offsets.get(mid)
        if lst is None:
            offsets[mid] = [pos]
        else:
            lst.append(pos)
        pos += length

    log = DataFlashLog(path=path, bad_bytes=bad, truncated=truncated)
    log.formats = {mf.name: mf for mf in formats_by_id.values()}
    log.offsets = {k: np.asarray(v, dtype=np.int64) for k, v in offsets.items()}
    log._buf = np.frombuffer(data, dtype=np.uint8)
    # Uzunluğu alanlarından kısa olan formatları ele (bozuk FMT)
    for name, mf in list(log.formats.items()):
        if name == "FMT":
            continue
        try:
            if mf.payload_size() + 3 > mf.length:
                del log.formats[name]
        except DataFlashError:
            del log.formats[name]
    return log
