"""fla REST API (FastAPI).

Çalıştırma:  fla api   →  http://127.0.0.1:8000/docs

Uç noktalar:
  GET  /health                 sürüm ve durum
  GET  /analyzers              kayıtlı analiz modülleri
  POST /analyze                log yükle → analiz sonucu (JSON)
  POST /report?format=html|pdf log yükle → rapor dosyası
  POST /swarm                  birden fazla log → sürü analizi (JSON)
"""

from __future__ import annotations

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
            name = Path(f.filename or f"log{i}.bin").name
            if Path(name).suffix.lower() not in allowed:
                raise HTTPException(
                    415, f"Desteklenmeyen dosya türü: {name} (izinli: {', '.join(sorted(allowed))})"
                )
            p = Path(d) / f"{i}_{name}"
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


def _run(path: str, ml: bool, profile: str | None) -> Any:
    from fla.parsers import UnsupportedFormatError
    from fla.pipeline import analyze_path

    try:
        return analyze_path(path, profile=profile, ml=ml, use_cache=False)
    except (UnsupportedFormatError, ValueError) as exc:
        raise HTTPException(422, f"Log okunamadı: {exc}") from exc
    except KeyError as exc:
        raise HTTPException(400, f"Geçersiz profil: {exc}") from exc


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
        stem = Path(file.filename or "log").stem
        if format == "pdf":
            from fla.report.pdf import render_pdf

            return Response(render_pdf(res), media_type="application/pdf",
                            headers={"Content-Disposition": f'attachment; filename="{stem}_rapor.pdf"'})  # fmt: skip
        from fla.report.html import render_html

        return HTMLResponse(
            render_html(res), headers={"Content-Disposition": f'inline; filename="{stem}_rapor.html"'}
        )


@app.post("/tlog")
def tlog(file: Annotated[UploadFile, File(description="Telemetri logu (.tlog)")]) -> dict[str, Any]:
    """Telemetri logu güvenlik denetimi: MAVLink imzalama, MAVLink1, komut kaynakları."""
    from fla.security.tlog_audit import audit_tlog

    with _saved([file], allowed={".tlog"}) as paths:
        d = audit_tlog(paths[0]).to_dict()
        d["path"] = file.filename
        return d


@app.post("/swarm")
def swarm(
    files: Annotated[list[UploadFile], File(description="En az 2 log")],
    min_sep: float = Query(3.0, gt=0, description="Minimum güvenli mesafe (m)"),
) -> dict[str, Any]:
    if len(files) < 2:
        raise HTTPException(400, "Sürü analizi için en az 2 log gerekli.")
    from fla.swarm.compare import analyze_swarm

    with _saved(files) as paths:
        names = [Path(f.filename or f"iha{i + 1}").stem for i, f in enumerate(files)]
        if len(set(names)) < len(names):
            names = [f"{n}_{i + 1}" for i, n in enumerate(names)]
        return analyze_swarm(paths, min_sep=min_sep, names=names).to_dict()
