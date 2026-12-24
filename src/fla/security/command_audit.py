"""Komut denetimi: uçuşta parametre/görev değişikliği, komut kaynakları, beklenmedik disarm."""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import airborne_intervals, altitude_series, fmt_time, haversine_m, in_intervals
from fla.models import Finding, FlightLog, Severity

SAFETY_PARAMS = [
    "FENCE_*", "RALLY_*", "FS_*", "BATT_FS_*", "BATT*_FS_*", "ARMING_*", "RTL_*", "GPS_*", "GPS[12]_*", "EK3_*",
    "EK2_*", "COMPASS_USE*", "SYSID_*", "MAV_*", "MAV*_OPTIONS", "THR_FAILSAFE", "GF_*", "COM_*", "NAV_RCL_ACT",
    "NAV_DLL_ACT", "SERIAL*_PROTOCOL", "MOT_*", "BRD_SAFETY*",
]  # fmt: skip
# Otopilotun kendisinin kaydettiği parametreler: istatistik sayaçları, uçuşta öğrenilen/kalibre edilen değerler
AUTOPILOT_PARAMS = [
    "STAT_*", "MOT_THST_HOVER", "Q_M_THST_HOVER", "COMPASS_OFS*", "COMPASS_LEARN", "ARSPD*_RATIO", "ARSPD*_OFFSET",
    "INS_GYR*OFFS_*", "INS_GYR*_CALTEMP", "AHRS_TRIM_*", "*GND_PRESS", "*GND_TEMP", "LOG_LASTFILE",
    "MIS_TOTAL",  # görev değişikliği SEC_MISSION_CHANGED ile raporlanır
    "LND_FLIGHT_T_*", "COM_FLIGHT_UUID", "EKF2_MAGBIAS_*", "EKF2_MAG_DECL", "CAL_*",
]  # fmt: skip
# Telemetri akış hızları: GCS bağlandığında kendiliğinden istenir ve kaydedilir
STREAM_RATES = ["RAW_SENS", "EXT_STAT", "RC_CHAN", "RAW_CTRL", "POSITION", "EXTRA[123]", "PARAMS", "ADSB"]
AUTOPILOT_PARAMS += [f"{prefix}*_{rate}" for prefix in ("SR", "MAV") for rate in STREAM_RATES]
AUTOTUNE_MODES = {"AUTOTUNE", "QAUTOTUNE"}
AUTOTUNE_PARAMS = ["ATC_*", "Q_A_*", "RLL*", "PTCH*", "YAW*"]

LOG_START_S = 10.0  # açılış dökümü (parametreler + görev) logun ilk saniyelerinde yazılır


def _matches(name: str, patterns: Iterable[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


def _content(cmd: dict[str, Any]) -> tuple[Any, ...]:
    values = [
        cmd.get("id"),
        cmd.get("lat"),
        cmd.get("lon"),
        cmd.get("alt"),
        cmd.get("frame"),
        *cmd.get("params", []),
    ]
    return tuple(None if isinstance(v, float) and math.isnan(v) else v for v in values)


def mission_changes(cmds: list[dict[str, Any]], armed: list[tuple[float, float]]) -> list[dict[str, Any]]:
    """Araç arm'lı iken içeriği değişen görev komutları.

    Bir kaydın arm'dan sonra yazılması tek başına değişiklik değildir: log arm ile başlıyorsa görevin tamamı arm'dan
    sonra dökülür, 4.6 öncesi ArduPilot da her görev adımı başlarken o adımı yeniden yazar. Bu yüzden içerik, bilinen
    görevle karşılaştırılır.
    """
    bursts: list[list[dict[str, Any]]] = []  # bir yükleme/döküm art arda kayıtlardan oluşur
    for x in cmds:
        if bursts and x["t"] - bursts[-1][-1]["t"] <= 1.0:
            bursts[-1].append(x)
        else:
            bursts.append([x])
    known: dict[int, tuple[Any, ...]] = {}
    total: int | None = None
    out: list[dict[str, Any]] = []
    for burst in bursts:
        new_total = int(burst[-1].get("total", -1))
        if total is None:  # logdaki ilk kayıtlar: uçuşta baştan sona yazılmışsa yeni yüklenmiş görevdir
            complete = len({x["num"] for x in burst}) >= new_total
            changed = burst if burst[0]["t"] > LOG_START_S and complete else []
        elif new_total != total:
            changed, known = burst, {}
        else:
            changed = [
                x
                for x in burst
                if x["num"] != 0  # 0 numara ev konumudur
                and (known[x["num"]] != _content(x) if x["num"] in known else len(known) >= total)
            ]
        known.update({x["num"]: _content(x) for x in burst})
        total = new_total
        out += [x for x in changed if in_intervals(np.array([x["t"]]), armed)[0]]
    return out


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
        expected = [*AUTOPILOT_PARAMS, *(c.get("param_change_whitelist") or [])]
        if any(e.get("type") == "mode" and e.get("mode") in AUTOTUNE_MODES for e in log.events):
            expected += AUTOTUNE_PARAMS
        changes = [
            p
            for p in log.param_changes
            if not _matches(p["name"], expected)
            and in_intervals(np.array([p["t"]]), armed or [(0, log.duration_s)])[0]
        ]
        if changes:
            safety = [p for p in changes if _matches(p["name"], SAFETY_PARAMS)]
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
                    plot_hint=["overview"],
                )
            )

        # ---------------------------------------------------------------- görev değişikliği
        cmds = [x for x in log.commands if x.get("source") == "CMD"]
        if cmds and armed:
            late = mission_changes(cmds, armed)
            if late:
                early = [x for x in cmds if x["t"] < late[0]["t"]]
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
                        f"Araç arm'lı iken {len(late)} görev komutu değişti (ilk {fmt_time(late[0]['t'])}).{far}",
                        "Görev güncellemesinin yetkili GCS'den yapıldığını doğrulayın; MAVLink2 imzalama ve "
                        "şifreli telemetri kullanın.",
                        t_start=late[0]["t"],
                        t_end=late[-1]["t"],
                        metrics={"mission_items_changed": len(late)},
                        plot_hint=["overview", "map"],
                    )
                )

        # ---------------------------------------------------------------- komut kaynakları
        mav = [
            x
            for x in log.commands
            if x.get("source") == "MAVC" and in_intervals(np.array([x["t"]]), armed)[0]
        ]
        sources = sorted({(x["src_sys"], x["src_comp"]) for x in mav})
        # Aracın kendi sistem kimliğiyle gelen komutlar üzerindeki görev bilgisayarındandır
        external = {s for s, _ in sources if s != log.system_id}
        if len(sources) > 1:
            own = ", araçtaki görev bilgisayarı" if len(external) < len({s for s, _ in sources}) else ""
            out.append(
                self.finding(
                    "SEC_MULTIPLE_COMMAND_SOURCES",
                    Severity.WARNING if len(external) > 1 else Severity.INFO,
                    "Uçuşta birden fazla kaynaktan komut alındı",
                    f"{len(mav)} MAVLink komutu {len(sources)} farklı sistem/bileşenden geldi: "
                    + ", ".join(f"sys {s}/comp {cc}" for s, cc in sources)
                    + f" ({len(external)} dış sistem{own}).",
                    "Tüm kaynakların (GCS, companion computer, ikinci GCS) bilinen cihazlar olduğunu doğrulayın.",
                    t_start=mav[0]["t"],
                    metrics={"command_sources": len(sources), "external_systems": len(external)},
                    plot_hint=["overview"],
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
                    t_start=e["t"],
                    context_s=5.0,
                    plot_hint=["overview"],
                )
            )
            break
        return out
