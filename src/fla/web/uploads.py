"""Yüklenen dosyaların adları: REST API ve web arayüzü için ortak."""

from __future__ import annotations

import re
import unicodedata
from pathlib import PurePosixPath
from urllib.parse import quote


def clean_name(name: str | None, default: str = "log.bin") -> str:
    """Dosya sistemine güvenle yazılabilen ad: klasörsüz, denetim karakteri yok ve kısa.

    Windows'ta yolun tamamı varsayılan olarak 259 karakterle sınırlıdır; geçici klasöre de yer kalmalı.
    """
    base = re.split(r"[\\/]", name or "")[-1]
    base = "".join(c for c in base if c.isprintable())
    base = re.sub(r'[<>:"|?*]', "_", base).strip(" .") or default
    p = PurePosixPath(base)
    return p.stem.encode()[:120].decode(errors="ignore") + p.suffix[:20]


def content_disposition(kind: str, filename: str) -> str:
    """RFC 6266 başlığı. HTTP başlığı yalnızca Latin-1 taşır; Türkçe ad ``filename*`` alanında UTF-8 gider."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", filename) if not unicodedata.combining(c))
    plain = re.sub(r"[^A-Za-z0-9._ -]", "_", plain)
    return f"{kind}; filename=\"{plain}\"; filename*=UTF-8''{quote(filename, safe='')}"
