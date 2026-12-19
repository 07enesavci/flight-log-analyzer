"""Komut denetimi: uçuşta parametre/görev değişikliği, komut kaynakları, beklenmedik disarm."""

from __future__ import annotations

import fnmatch
from typing import Any

import numpy as np

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import airborne_intervals, altitude_series, fmt_time, haversine_m, in_intervals
from fla.models import Finding, FlightLog, Severity

SAFETY_PARAMS = [
    "FENCE_*", "FS_*", "BATT_FS_*", "BATT*_FS_*", "ARMING_*", "RTL_*", "GPS_*", "EK3_*", "EK2_*",
    "COMPASS_USE*", "SYSID_*", "THR_FAILSAFE", "GF_*", "COM_*", "NAV_RCL_ACT", "NAV_DLL_ACT", "RTL_RETURN_ALT",
    "SERIAL*_PROTOCOL", "MOT_*", "BRD_SAFETY*",
]  # fmt: skip


def _is_safety(name: str) -> bool:
    return any(fnmatch.fnmatch(name, p) for p in SAFETY_PARAMS)


class CommandAuditAnalyzer(BaseAnalyzer):
    name = "command_audit"
    title_tr = "Komut denetimi"
    required = []
    category = "security"
    order = 210

    def can_run(self, log: FlightLog) -> bool:
        return True

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        c = self.section(cfg, "security")
        out: list[Finding] = []
        armed = log.armed_intervals() if log.events else []
        air = airborne_intervals(log, cfg)

        # ---------------------------------------------------------------- parametre değişiklikleri
        whitelist = set(c.get("param_change_whitelist") or [])
        changes = [
            p
            for p in log.param_changes
            if p["name"] not in whitelist
            and in_intervals(np.array([p["t"]]), armed or [(0, log.duration_s)])[0]
        ]
        if changes:
            safety = [p for p in changes if _is_safety(p["name"])]
            lines = [f"{fmt_time(p['t'])} {p['name']}: {p['old']:g} → {p['new']:g}" for p in changes[:8]]
            out.append(
                self.finding(
                    "SEC_PARAM_CHANGE_INFLIGHT",
                    Severity.CRITICAL if safety else Severity.WARNING,
                    "Uçuş sırasında parametre değiştirildi",
                    f"Araç arm'lı iken {len(changes)} parametre değişikliği kaydedildi: "
                    + "; ".join(lines)
                    + (
                        f". Güvenlikle ilgili parametreler: {', '.join(sorted({p['name'] for p in safety}))}."
                        if safety
                        else "."
                    ),
                    "Değişikliği ekibinizden birinin bilerek yapıp yapmadığını doğrulayın (ör. uçuşta PID "
                    "ayarı). Bilinmeyen değişiklikler yetkisiz telemetri erişimine işaret eder: telemetri "
                    "bağlantısını şifreleyin/imzalayın (MAVLink2 signing).",
                    t_start=changes[0]["t"],
                    t_end=changes[-1]["t"],
                    metrics={"param_changes": len(changes), "safety_param_changes": len(safety)},
                    plot_hint=["timeline"],
                )
            )

        # ---------------------------------------------------------------- görev değişikliği
        cmds = [x for x in log.commands if x.get("source") == "CMD"]
        if cmds and armed:
            first_arm = armed[0][0]
            late = [x for x in cmds if x["t"] > first_arm + 1.0]
            if late:
                early = [x for x in cmds if x["t"] <= first_arm + 1.0]
                far = ""
                ref = [x for x in early if np.isfinite(x.get("lat", np.nan)) and abs(x.get("lat", 0)) > 1e-6]
                if ref:
                    lat0, lon0 = ref[0]["lat"], ref[0]["lon"]
                    dists = [
                        float(
                            haversine_m(
                                np.array(lat0), np.array(lon0), np.array(x["lat"]), np.array(x["lon"])
                            )
                        )
                        for x in late
                        if np.isfinite(x.get("lat", np.nan)) and abs(x.get("lat", 0)) > 1e-6
                    ]
                    if dists and max(dists) > 100:
                        far = f" Yeni noktalardan biri ilk görev noktasından {max(dists):.0f} m uzakta."
                out.append(
                    self.finding(
                        "SEC_MISSION_CHANGED",
                        Severity.WARNING,
                        "Görev (mission) uçuş sırasında değiştirildi",
                        f"Arm sonrası {len(late)} görev komutu yeniden yazıldı (ilk {fmt_time(late[0]['t'])}).{far}",
                        "Görev güncellemesinin yetkili GCS'den yapıldığını doğrulayın; MAVLink2 imzalama ve "
                        "şifreli telemetri kullanın.",
                        t_start=late[0]["t"],
                        t_end=late[-1]["t"],
                        metrics={"mission_items_changed": len(late)},
                        plot_hint=["timeline", "map"],
                    )
                )

        # ---------------------------------------------------------------- komut kaynakları
        mav = [
            x
            for x in log.commands
            if x.get("source") == "MAVC" and in_intervals(np.array([x["t"]]), armed)[0]
        ]
        sources = sorted({(x.get("src_sys"), x.get("src_comp")) for x in mav})
        if len(sources) > 1:
            out.append(
                self.finding(
                    "SEC_MULTIPLE_COMMAND_SOURCES",
                    Severity.WARNING,
                    "Uçuşta birden fazla kaynaktan komut alındı",
                    f"{len(mav)} MAVLink komutu {len(sources)} farklı sistem/bileşenden geldi: "
                    + ", ".join(f"sys {s}/comp {cc}" for s, cc in sources)
                    + ".",
                    "Tüm kaynakların (GCS, companion computer, ikinci GCS) bilinen cihazlar olduğunu doğrulayın.",
                    t_start=mav[0]["t"],
                    metrics={"command_sources": len(sources)},
                    plot_hint=["timeline"],
                )
            )

        # ---------------------------------------------------------------- havada disarm
        alt = altitude_series(log)
        crash_t = [e["t"] for e in log.events if e.get("type") == "crash"]
        for e in log.events:
            if e.get("type") != "disarm" or not in_intervals(np.array([e["t"]]), air)[0]:
                continue
            if any(abs(e["t"] - tc) < 5 for tc in crash_t):
                continue
            a = (
                float(np.interp(e["t"], alt.index.to_numpy(dtype=float), alt.to_numpy()))
                if alt is not None
                else None
            )
            if a is not None and a < 2.0:
                continue
            out.append(
                self.finding(
                    "SEC_UNEXPECTED_DISARM",
                    Severity.CRITICAL,
                    "Havada beklenmedik disarm",
                    f"{fmt_time(e['t'])} anında araç havadayken"
                    + (f" (≈{a:.0f} m)" if a is not None else "")
                    + " motorlar disarm edildi ve çarpma kaydı yok.",
                    "Disarm komutunun kaynağını (kumanda anahtarı, GCS, acil durdurma) belirleyin.",
                    t_start=e["t"] - 5,
                    t_end=e["t"] + 1,
                    plot_hint=["timeline"],
                )
            )
            break
        return out
