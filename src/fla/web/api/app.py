"""fla REST API (FastAPI).

Çalıştırma:  fla api   →  http://127.0.0.1:8000/docs

Uç noktalar:
  GET  /health                 sürüm ve durum
  GET  /analyzers              kayıtlı analiz modülleri
  POST /analyze                log yükle → analiz sonucu (JSON)
  POST /report?format=html|pdf log yükle → rapor dosyası
  POST /swarm                  birden fazla log → sürü analizi (JSON)
  POST /tlog                   telemetri kaydı → bağlantı güvenliği denetimi (JSON)

Yüklenen dosyalar yalnızca istek süresince geçici klasörde tutulur; önbelleğe yazılmaz.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, Response

from fla import __version__
from fla.web.uploads import clean_name, content_disposition

log = logging.getLogger(__name__)

MAX_UPLOAD_MB = float(os.environ.get("FLA_API_MAX_MB", 512))
ALLOWED = {".bin", ".ulg", ".log"}

app = FastAPI(
    title="Uçuş Log Analizcisi API",
    version=__version__,
    description="ArduPilot (.bin/.log) ve PX4 (.ulg) uçuş loglarının otomatik analizi. Yanıtlar Türkçedir.",
)


@contextmanager
def _saved(files: list[UploadFile], allowed: set[str] | None = None) -> Iterator[list[str]]:
    allowed = allowed or ALLOWED
    d = tempfile.mkdtemp(prefix="fla_api_")
    try:
        paths = []
        for i, f in enumerate(files):
            name = clean_name(f.filename, f"log{i}.bin")
            if Path(name).suffix.lower() not in allowed:
                raise HTTPException(
                    415, f"Desteklenmeyen dosya türü: {name} (izinli: {', '.join(sorted(allowed))})"
                )
            p = Path(d) / str(i) / name  # aynı adlı iki dosya olabilir; ad raporda göründüğü için değişmez
            p.parent.mkdir()
            size = 0
            with p.open("wb") as out:
                while chunk := f.file.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_UPLOAD_MB * 1e6:
                        raise HTTPException(413, f"Dosya çok büyük (sınır {MAX_UPLOAD_MB:.0f} MB).")
                    out.write(chunk)
            paths.append(str(p))
        yield paths
    finally:
        shutil.rmtree(d, ignore_errors=True)


@contextmanager
def _readable() -> Iterator[None]:
    """Okunamayan log sunucu hatası (500) değil, istemci hatasıdır (422)."""
    try:
        yield
    except (ValueError, OSError) as exc:
        raise HTTPException(422, f"Log okunamadı: {exc}") from exc


def _check_config(profile: str | None = None) -> None:
    """Yanlış profil istemcinin, okunamayan ``FLA_CONFIG`` sunucunun hatasıdır; ikisi de log hatası sayılmaz."""
    import yaml

    from fla.config import load_config

    try:
        load_config(None, profile)
    except KeyError as exc:
        raise HTTPException(400, f"Geçersiz profil: {exc.args[0]}") from exc
    except (OSError, ValueError, yaml.YAMLError) as exc:
        log.error("FLA_CONFIG kullanılamıyor: %s", exc)
        raise HTTPException(
            500, "Sunucunun eşik dosyası (FLA_CONFIG) kullanılamıyor; ayrıntı sunucu günlüğünde."
        ) from exc


def _run(path: str, ml: bool, profile: str | None) -> Any:
    from fla.pipeline import analyze_path

    _check_config(profile)
    with _readable():
        return analyze_path(path, profile=profile, ml=ml, use_cache=False)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/analyzers")
def analyzers() -> list[dict[str, Any]]:
    from fla.analyzers import discover

    return [
        {"name": n, "title": c.title_tr, "category": c.category, "required": list(c.required)}
        for n, c in discover().items()
    ]


@app.post("/analyze")
def analyze(
    file: Annotated[UploadFile, File(description="Log dosyası (.bin, .ulg, .log)")],
    ml: bool = Query(False, description="ML anomali tespiti"),
    profile: str | None = Query(None, description="Araç profili: small, large, liion"),
) -> dict[str, Any]:
    with _saved([file]) as paths:
        res = _run(paths[0], ml, profile)
        d = res.to_dict()
        d["file"] = file.filename
        return d


@app.post("/report")
def report(
    file: Annotated[UploadFile, File()],
    format: str = Query("html", pattern="^(html|pdf)$"),
    ml: bool = False,
    profile: str | None = None,
) -> Response:
    with _saved([file]) as paths:
        res = _run(paths[0], ml, profile)
        kind = "attachment" if format == "pdf" else "inline"
        name = f"{Path(paths[0]).stem}_rapor.{format}"
        headers = {"Content-Disposition": content_disposition(kind, name)}
        if format == "pdf":
            from fla.report.pdf import render_pdf

            return Response(render_pdf(res), media_type="application/pdf", headers=headers)
        from fla.report.html import render_html

        return HTMLResponse(render_html(res), headers=headers)


@app.post("/tlog")
def tlog(file: Annotated[UploadFile, File(description="Telemetri logu (.tlog)")]) -> dict[str, Any]:
    """Telemetri logu güvenlik denetimi: MAVLink imzalama, MAVLink1, komut kaynakları."""
    from fla.security.tlog_audit import audit_tlog

    with _saved([file], allowed={".tlog"}) as paths, _readable():
        d = audit_tlog(paths[0]).to_dict()
        d["path"] = file.filename
        return d


@app.post("/swarm")
def swarm(
    files: Annotated[list[UploadFile], File(description="En az 2 log")],
    min_sep: float | None = Query(None, gt=0, description="Minimum güvenli mesafe (m); varsayılan 3"),
) -> dict[str, Any]:
    if len(files) < 2:
        raise HTTPException(400, "Sürü analizi için en az 2 log gerekli.")
    from fla.swarm.compare import analyze_swarm

    _check_config()

    with _saved(files) as paths, _readable():
        names = [Path(p).stem for p in paths]
        if len(set(names)) < len(names):
            names = [f"{n}_{i + 1}" for i, n in enumerate(names)]
        return analyze_swarm(paths, min_sep=min_sep, names=names, use_cache=False).to_dict()
