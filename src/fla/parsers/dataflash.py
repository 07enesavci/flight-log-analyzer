"""Hızlı, numpy tabanlı ArduPilot DataFlash (.bin) okuyucu.

pymavlink'in ``DFReader``'ı mesajları tek tek Python nesnesine çevirdiği için
büyük loglarda yavaştır. Bu modül dosyayı bir kez tarayıp her mesaj tipinin
konumlarını (offset) toplar, ardından her tipi tek seferde numpy yapılandırılmış
dizisi olarak çözer. Bozuk/yarım kalmış loglarda bir sonraki geçerli başlığa
atlayarak (resync) devam eder. Metin biçimli ``.log`` dosyaları için
:func:`read_text_log` aynı arayüzü verir.

Format referansı: https://ardupilot.org/dev/docs/code-overview-adding-a-new-log-message.html
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from fla.parsers.timestamps import valid_times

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
    "g": ("<f2", None),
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

    def time_column(self) -> str | None:
        """Açılıştan beri geçen zamanı tutan alan. Eski GPS mesajında TimeMS GPS hafta zamanıdır, sayılmaz."""
        if "TimeUS" in self.columns:
            return "TimeUS"
        return "TimeMS" if "TimeMS" in self.columns and not self.name.startswith("GPS") else None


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
            best = max(self._times_us(), key=lambda x: len(x[1]), default=None)
            if best is None:
                self._time_ref = (np.zeros(0, dtype=np.int64), np.zeros(0))
            else:
                ref_offs = self.offsets[self.formats[best[0]].type_id]
                order = np.argsort(ref_offs, kind="stable")
                self._time_ref = (ref_offs[order], best[1][order])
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

    def _times_us(self) -> list[tuple[str, np.ndarray]]:
        """Zaman alanı olan her mesaj tipi için (ad, zaman damgaları µs). Diğer alanlar çözülmez."""
        out: list[tuple[str, np.ndarray]] = []
        for name, fmt in self.formats.items():
            col, offs = fmt.time_column(), self.offsets.get(fmt.type_id)
            if col is None or offs is None or len(offs) == 0:
                continue
            if name in self._cache:
                t = self._cache[name][col].to_numpy(dtype=np.float64)
            elif self._buf is not None:
                sub, at = fmt.dtype().fields[col][:2]  # type: ignore[index]  # alanı olan dtype'ta None değil
                idx = offs[:, None] + (3 + at + np.arange(sub.itemsize))[None, :]
                t = self._buf[idx].view(sub).reshape(-1).astype(np.float64)
            else:  # metin logunda çözülmemiş tip
                continue
            out.append((name, t if col == "TimeUS" else t * 1000.0))
        return out

    def drop_bad_times(self) -> None:
        """Zaman damgası dosyadaki komşu kayıtlarla tutarsız (bozulmuş) kayıtları atar."""
        times = self._times_us()
        if not times:
            return
        offs = np.concatenate([self.offsets[self.formats[n].type_id] for n, _ in times])
        order = np.argsort(offs, kind="stable")
        ok = np.empty(len(offs), dtype=bool)
        ok[order] = valid_times(np.concatenate([t for _, t in times])[order] / 1e6)
        if ok.all():
            return
        for (name, _), keep in zip(
            times, np.split(ok, np.cumsum([len(t) for _, t in times])[:-1]), strict=True
        ):
            fmt = self.formats[name]
            self.offsets[fmt.type_id] = self.offsets[fmt.type_id][keep]
            self.bad_bytes += int((~keep).sum()) * fmt.length
            if name in self._cache:
                self._cache[name] = self._cache[name][keep].reset_index(drop=True)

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
    log.drop_bad_times()
    return log


# ---------------------------------------------------------------------- metin (.log)
def _parse_text_fmt(rest: str, type_id: int) -> MessageFormat | None:
    parts = [x.strip() for x in rest.split(",", 4)]
    if len(parts) < 5:
        return None
    _, length, name, fmt, cols = parts
    columns = [c.strip() for c in cols.split(",")]
    if not name or not length.isdigit() or len(columns) != len(fmt) or set(fmt) - set(FORMAT_TYPES):
        return None
    return MessageFormat(type_id, int(length), name, fmt, columns)


def _text_frame(mf: MessageFormat, rows: list[list[str]]) -> tuple[pd.DataFrame, np.ndarray]:
    """Metin alanlarını format karakterine göre çevirir. Sayı alanı çözülemeyen satırlar geçersiz sayılır."""
    ok = np.ones(len(rows), dtype=bool)
    data: dict[str, object] = {}
    for ch, col, vals in zip(mf.fmt, mf.dtype().names or (), zip(*rows, strict=True), strict=True):
        if ch in "nNZ":
            data[col] = np.array(vals, dtype=object)
        elif ch == "a":
            arrays = [np.array(re.findall(r"-?\d+", v), dtype=np.int64) for v in vals]
            ok &= np.array([len(a) == 32 for a in arrays])
            data[col] = arrays
        else:
            num = pd.to_numeric(pd.Series(vals), errors="coerce")
            text = num.isna().to_numpy() & np.array([v.lower().lstrip("-") != "nan" for v in vals])
            if ch == "M" and text.any():  # uçuş modu numara yerine adıyla yazılmış
                data[col] = np.array(vals, dtype=object)
                continue
            ok &= ~text
            data[col] = num.to_numpy()
    df = pd.DataFrame(data)
    return (df if ok.all() else df[ok].reset_index(drop=True)), ok


def read_text_log(path: str | Path, names: Iterable[str] | None = None) -> DataFlashLog:
    """Metin biçimli DataFlash logunu (``.log``, ör. Mission Planner "Convert .Bin to .Log") okur.

    Değerler metinde ölçeklenmiş hâldedir. Bozuk veya alanı eksik satırlar atlanır ve ``bad_bytes`` ile sayılır.
    ``names`` verilirse yalnızca bu mesaj tipleri çözülür (diğerleri sadece sayılır).
    """
    log = DataFlashLog(path=str(path))
    log.formats["FMT"] = MessageFormat(FMT_ID, FMT_LEN, "FMT", FMT_FORMAT, FMT_COLUMNS.split(","))
    wanted = None if names is None else set(names)
    rows: dict[str, list[list[str]]] = {}
    offsets: dict[str, list[int]] = {}
    pos = 0
    with open(path, "rb") as fh:
        for raw in fh:
            start, pos = pos, pos + len(raw)
            name, _, rest = raw.decode("utf-8", errors="replace").strip().partition(",")
            name = name.strip()
            if name == "FMT":
                new = _parse_text_fmt(rest, type_id=FMT_ID + len(log.formats))
                if new is None:
                    log.bad_bytes += len(raw)
                elif new.name not in log.formats:
                    log.formats[new.name] = new
                continue
            mf = log.formats.get(name)
            if mf is None:
                log.bad_bytes += len(raw) if name else 0
                continue
            # son alan metinse (MSG) virgül içerebilir; dizi alanları köşeli parantez içindedir
            split = re.split(r",(?![^\[]*\])", rest) if "a" in mf.fmt else rest.split(",", len(mf.fmt) - 1)
            if len(split) != len(mf.fmt):
                log.bad_bytes += len(raw)
                continue
            offsets.setdefault(name, []).append(start)
            if wanted is None or name in wanted:
                rows.setdefault(name, []).append([v.strip() for v in split])
    for name, offs in offsets.items():
        kept = np.asarray(offs, dtype=np.int64)
        if name in rows:
            df, ok = _text_frame(log.formats[name], rows.pop(name))
            log.bad_bytes += int((~ok).sum()) * log.formats[name].length
            kept = kept[ok]
            log._cache[name] = df
        log.offsets[log.formats[name].type_id] = kept
    log.drop_bad_times()
    return log
