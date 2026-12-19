"""Sürü (çoklu İHA) karşılaştırma: araçlar arası mesafe, ayrılma ihlali, formasyon hatası, filo sağlığı."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from fla.analyzers.util import fmt_time, runs, to_local_ne
from fla.models import AnalysisResult, Finding, Severity
from fla.swarm.sync import SyncedTrack, synchronize


@dataclass
class SwarmResult:
    names: list[str]
    results: list[AnalysisResult]
    tracks: list[SyncedTrack]
    min_sep: float
    pair_min: dict[str, float] = field(default_factory=dict)  # "a–b" → min mesafe
    distance_series: dict[str, list[float]] = field(default_factory=dict)  # "a–b" → mesafe dizisi
    violations: list[dict[str, Any]] = field(default_factory=list)
    formation_error: dict[str, float] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)

    @property
    def vehicles(self) -> list[dict[str, Any]]:
        out = []
        for name, r, tr in zip(self.names, self.results, self.tracks, strict=True):
            c = r.counts()
            out.append({
                "name": name, "score": r.score, "label": r.score_label, "critical": c["critical"],
                "warning": c["warning"], "sync": {"gps": "GPS zamanı", "arm": "arm anı", "none": "yok"}[tr.method],
                "offset_s": round(tr.offset_s, 2), "formation_error_m": self.formation_error.get(name),
                "duration_s": r.log.duration_s, "top": [f.title for f in r.health_findings[:3]],
            })  # fmt: skip
        return out

    @property
    def weakest(self) -> str:
        return min(zip(self.names, self.results, strict=True), key=lambda nr: nr[1].score)[0]

    @property
    def min_distance(self) -> float | None:
        return min(self.pair_min.values()) if self.pair_min else None

    @property
    def min_pair(self) -> str | None:
        return min(self.pair_min, key=lambda k: self.pair_min[k]) if self.pair_min else None

    @property
    def fleet_score(self) -> int:
        return int(round(float(np.mean([r.score for r in self.results])))) if self.results else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "vehicles": self.vehicles,
            "weakest": self.weakest,
            "fleet_score": self.fleet_score,
            "min_separation_m": self.min_sep,
            "min_distance_m": self.min_distance,
            "min_pair": self.min_pair,
            "pair_min_distance_m": self.pair_min,
            "violations": self.violations,
            "formation_error_m": self.formation_error,
            "findings": [f.to_dict() for f in self.findings],
        }


def _ne_up(tracks: list[SyncedTrack]) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    lat0 = float(np.nanmedian(np.concatenate([t.lat for t in tracks])))
    lon0 = float(np.nanmedian(np.concatenate([t.lon for t in tracks])))
    ns, es, us = [], [], []
    for t in tracks:
        n, e = to_local_ne(t.lat, t.lon, lat0, lon0)
        ns.append(np.asarray(n))
        es.append(np.asarray(e))
        us.append(t.alt)
    return ns, es, us


def analyze_swarm(
    paths: list[str],
    min_sep: float | None = None,
    formation_path: str | None = None,
    names: list[str] | None = None,
    cfg: dict[str, Any] | None = None,
) -> SwarmResult:
    from fla.config import load_config
    from fla.pipeline import analyze_flight
    from fla.parsers import load_log

    cfg = cfg or load_config()
    scfg = cfg.get("swarm", {})
    min_sep = float(min_sep if min_sep is not None else scfg.get("min_separation_m", 3.0))
    logs = [load_log(p) for p in paths]
    if names is None:
        names = []
        for p, lg in zip(paths, logs, strict=True):
            sysid = lg.params.get("SYSID_THISMAV", lg.params.get("MAV_SYS_ID"))
            stem = Path(p).stem
            names.append(f"{stem}" + (f" (#{int(sysid)})" if sysid and len(set(paths)) == len(paths) else ""))
        if len(set(names)) < len(names):
            names = [f"{n} [{i + 1}]" for i, n in enumerate(names)]
    results = [analyze_flight(lg, cfg) for lg in logs]
    tracks = synchronize(logs, names, hz=float(scfg.get("resample_hz", 10.0)))
    res = SwarmResult(names=names, results=results, tracks=tracks, min_sep=min_sep)

    ns, es, us = _ne_up(tracks)
    t = tracks[0].t
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            d = np.sqrt((ns[i] - ns[j]) ** 2 + (es[i] - es[j]) ** 2 + np.nan_to_num(us[i] - us[j]) ** 2)
            both = tracks[i].airborne & tracks[j].airborne & np.isfinite(d)
            key = f"{names[i]} – {names[j]}"
            if not both.any():
                continue
            res.pair_min[key] = float(np.min(d[both]))
            res.distance_series[key] = np.where(both, d, np.nan).round(2).tolist()
            bad = both & (d < min_sep)
            for a, b in runs(bad, t, min_duration=0.0):
                sel = (t >= a) & (t <= b)
                k = int(np.nanargmin(np.where(sel, d, np.inf)))
                res.violations.append({
                    "a": names[i], "b": names[j], "t_start": float(a), "t_end": float(b),
                    "dist": float(d[k]), "lat": float(tracks[i].lat[k]) if np.isfinite(tracks[i].lat[k]) else None,
                    "lon": float(tracks[i].lon[k]) if np.isfinite(tracks[i].lon[k]) else None,
                })  # fmt: skip

    # ---------------------------------------------------------------- formasyon hatası
    fly = np.all([tr.airborne for tr in tracks], axis=0)
    target = None
    if formation_path:
        target = json.loads(Path(formation_path).read_text(encoding="utf-8"))
    if fly.sum() > 20:
        cn = np.nanmean(np.vstack(ns), axis=0)
        ce = np.nanmean(np.vstack(es), axis=0)
        for k, name in enumerate(names):
            rn, re_ = ns[k] - cn, es[k] - ce
            if target and name in target.get("offsets", {}):
                on, oe = target["offsets"][name][:2]
            else:  # hedef verilmediyse aracın ortalama konumu hedef kabul edilir (formasyon kararlılığı)
                on, oe = float(np.nanmedian(rn[fly])), float(np.nanmedian(re_[fly]))
            err = np.hypot(rn[fly] - on, re_[fly] - oe)
            res.formation_error[name] = round(float(np.sqrt(np.nanmean(err**2))), 2)

    # ---------------------------------------------------------------- bulgular
    if res.violations:
        worst = min(res.violations, key=lambda v: v["dist"])
        pairs = sorted({f"{v['a']} – {v['b']}" for v in res.violations})
        res.findings.append(Finding(
            analyzer="swarm", code="SWARM_SEPARATION", severity=Severity.CRITICAL,
            title="Minimum ayrılma mesafesi ihlali",
            description=(f"{len(res.violations)} kez araçlar {min_sep:.1f} m'den fazla yaklaştı. En yakın: "
                         f"{worst['a']} – {worst['b']} {worst['dist']:.1f} m ({fmt_time(worst['t_start'])}). "
                         f"Etkilenen çiftler: {', '.join(pairs)}."),
            recommendation=("Görev planındaki araçlar arası mesafeyi artırın, GPS doğruluğunu (RTK) iyileştirin, "
                            "çarpışma önleme (ArduPilot AVOID_*, ADSB/OA) özelliklerini etkinleştirin."),
            t_start=worst["t_start"], t_end=worst["t_end"], metrics={"count": len(res.violations),
                                                                    "min_dist_m": worst["dist"]},
        ))  # fmt: skip
    warn_m = float(scfg.get("formation_warn_m", 5.0))
    for name, e in res.formation_error.items():
        if e > warn_m:
            res.findings.append(Finding(
                analyzer="swarm", code="SWARM_FORMATION_ERROR", severity=Severity.WARNING,
                title=f"{name}: formasyon hatası yüksek",
                description=f"{name} formasyondaki konumundan ortalama (RMS) {e:.1f} m saptı (eşik {warn_m:.1f} m).",
                recommendation="Aracın konum tutma (GPS/EKF) ve hız kontrol ayarlarını, rüzgâr koşullarını kontrol edin.",
                metrics={"rms_m": e},
            ))  # fmt: skip
    if any(tr.method != "gps" for tr in tracks):
        res.findings.append(Finding(
            analyzer="swarm", code="SWARM_SYNC_APPROX", severity=Severity.INFO,
            title="Zaman senkronizasyonu yaklaşık",
            description="Bazı loglarda GPS zamanı yok; loglar ilk arm anına göre hizalandı. Mesafeler yaklaşıktır.",
            recommendation="Tüm araçlarda GPS zaman kaydının açık olduğundan emin olun.",
        ))  # fmt: skip
    weakest = res.weakest
    wr = res.results[res.names.index(weakest)]
    if wr.score < 80:
        res.findings.append(Finding(
            analyzer="swarm", code="SWARM_WEAKEST", severity=Severity.WARNING if wr.score >= 50 else Severity.CRITICAL,
            title=f"En zayıf halka: {weakest} (skor {wr.score})",
            description="; ".join(f.title for f in wr.health_findings[:4]) or "Ayrıntı için aracın raporuna bakın.",
            recommendation="Bu aracın bireysel raporundaki önerileri uygulayın; sürü görevinden önce sorunu giderin.",
        ))  # fmt: skip
    return res
