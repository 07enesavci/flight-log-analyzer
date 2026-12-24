"""Telemetri logu (.tlog) güvenlik denetimi: MAVLink sürümü, paket imzalama ve komut kaynakları.

``.tlog``, yer istasyonunun (Mission Planner, QGroundControl) telsiz üzerinden gördüğü ham MAVLink akışıdır:
her paketin önünde 8 baytlık (büyük endian, µs) zaman damgası bulunur. Uçuş kontrolcüsünün kendi logunda
(.bin/.ulg) görünmeyen bilgiler burada vardır:

* paket MAVLink1 mi MAVLink2 mi, MAVLink2 paketi **imzalı** mı (``incompat_flags`` bit 0);
* hangi sistem/bileşen kimliğinin (sysid/compid) araca komut, mod, görev veya parametre gönderdiği.

Bu modül imzanın kriptografik doğruluğunu kontrol etmez (anahtar gerekir). İmzalı ve imzasız paketlerin
oranına ve komut kaynaklarına bakar.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fla.analyzers.util import fmt_time
from fla.models import Finding, Severity
from fla.security.link_security import SIGNING_ARDUPILOT, SIGNING_PX4

MAV_TYPE_GCS = 6
MAV_TYPE_NAMES = {
    1: "uçak", 2: "quadrotor", 3: "coaxial", 4: "helikopter", 6: "GCS", 10: "rover", 11: "tekne",
    12: "denizaltı", 13: "hexarotor", 14: "octorotor", 15: "tricopter", 18: "onboard bilgisayar",
    19: "VTOL", 20: "VTOL", 21: "VTOL", 26: "gimbal", 27: "ADS-B",
}  # fmt: skip

# Araca bir şey yaptıran (durum değiştiren) mesajlar
COMMAND_MSGS = {
    "COMMAND_LONG", "COMMAND_INT", "SET_MODE", "MISSION_COUNT", "MISSION_ITEM", "MISSION_ITEM_INT",
    "MISSION_CLEAR_ALL", "MISSION_SET_CURRENT", "PARAM_SET", "SET_POSITION_TARGET_LOCAL_NED",
    "SET_POSITION_TARGET_GLOBAL_INT", "SET_ATTITUDE_TARGET", "RC_CHANNELS_OVERRIDE", "MANUAL_CONTROL",
    "SET_HOME_POSITION", "FENCE_POINT", "RALLY_POINT", "SETUP_SIGNING", "SET_GPS_GLOBAL_ORIGIN",
}  # fmt: skip

# Sık görülen komut numaraları (MAV_CMD)
MAV_CMD_NAMES = {
    16: "NAV_WAYPOINT", 20: "RETURN_TO_LAUNCH", 21: "LAND", 22: "TAKEOFF", 176: "DO_SET_MODE",
    183: "DO_SET_SERVO", 185: "DO_FLIGHTTERMINATION", 192: "DO_REPOSITION", 246: "PREFLIGHT_REBOOT",
    300: "MISSION_START", 400: "ARM_DISARM", 511: "SET_MESSAGE_INTERVAL", 512: "REQUEST_MESSAGE",
    519: "REQUEST_PROTOCOL_VERSION", 520: "REQUEST_AUTOPILOT_CAPABILITIES",
}  # fmt: skip
# Durum değiştirmeyen, yalnızca veri isteyen komutlar
_QUERY_CMDS = {511, 512, 519, 520, 521, 522, 525, 528}


@dataclass
class TlogAudit:
    path: str
    duration_s: float = 0.0
    packets: int = 0
    mavlink1: int = 0
    mavlink2: int = 0
    signed: int = 0
    vehicles: dict[int, str] = field(default_factory=dict)  # sysid → araç tipi
    gcs: set[int] = field(default_factory=set)  # GCS heartbeat'i gönderen sysid'ler
    sources: dict[str, dict[str, Any]] = field(default_factory=dict)  # "sysid/compid" → istatistik
    commands: list[dict[str, Any]] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    @property
    def signed_fraction(self) -> float:
        return self.signed / self.mavlink2 if self.mavlink2 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "duration_s": round(self.duration_s, 1),
            "packets": self.packets,
            "mavlink1": self.mavlink1,
            "mavlink2": self.mavlink2,
            "signed": self.signed,
            "signed_fraction": round(self.signed_fraction, 4),
            "vehicles": {str(k): v for k, v in self.vehicles.items()},
            "gcs": sorted(self.gcs),
            "sources": self.sources,
            "commands": self.commands[:500],
            "findings": [f.to_dict() for f in self.findings],
        }


def _cmd_label(msg: Any) -> str:
    t = msg.get_type()
    if t in ("COMMAND_LONG", "COMMAND_INT"):
        c = int(getattr(msg, "command", -1))
        return f"{t}:{MAV_CMD_NAMES.get(c, c)}"
    if t == "PARAM_SET":
        pid = getattr(msg, "param_id", "")
        pid = pid.decode(errors="replace") if isinstance(pid, bytes) else str(pid)
        return f"PARAM_SET:{pid.rstrip(chr(0))}={getattr(msg, 'param_value', '')}"
    return t


def audit_tlog(path: str | Path, cfg: dict[str, Any] | None = None) -> TlogAudit:
    """``.tlog`` dosyasını okuyup MAVLink bağlantı güvenliği bulgularını üretir."""
    from fla.parsers.tlog import read_tlog

    c = (cfg or {}).get("security", {}) or {}
    a = TlogAudit(path=str(path))
    t0: float | None = None
    t_last = 0.0
    src: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"packets": 0, "signed": 0, "mavlink1": 0, "types": Counter()}
    )
    for msg in read_tlog(path):
        ts = float(getattr(msg, "_timestamp", 0.0) or 0.0)
        if t0 is None:
            t0 = ts
        t = ts - t0
        t_last = max(t_last, t)
        buf = msg.get_msgbuf()
        sys_id, comp_id = msg.get_srcSystem(), msg.get_srcComponent()
        key = f"{sys_id}/{comp_id}"
        s = src[key]
        s["packets"] += 1
        signed = bool(buf and buf[0] == 0xFD and len(buf) > 2 and buf[2] & 0x01)
        s["signed"] += signed
        s["mavlink1"] += not (buf and buf[0] == 0xFD)
        mt = msg.get_type()
        s["types"][mt] += 1
        if mt == "HEARTBEAT":
            typ = int(getattr(msg, "type", 0))
            if typ == MAV_TYPE_GCS:
                a.gcs.add(sys_id)
            elif comp_id == 1 and typ not in (26, 27):
                a.vehicles[sys_id] = MAV_TYPE_NAMES.get(typ, f"tip {typ}")
        if mt in COMMAND_MSGS:
            if mt in ("COMMAND_LONG", "COMMAND_INT") and int(getattr(msg, "command", -1)) in _QUERY_CMDS:
                continue
            a.commands.append(
                {
                    "t": round(t, 2),
                    "source": key,
                    "target": int(getattr(msg, "target_system", -1)),
                    "what": _cmd_label(msg),
                    "signed": signed,
                }
            )
    # Tanınmayan mesaj numarasında sağlama toplamı denetlenemez: hiç doğrulanmış mesajı olmayan kaynak
    # bozuk baytlardan türemiştir (telemetri kaydı olmayan dosyada bunların hepsi böyledir).
    src = {k: v for k, v in src.items() if any(not n.startswith("UNKNOWN") for n in v["types"])}
    a.packets = sum(v["packets"] for v in src.values())
    a.signed = sum(v["signed"] for v in src.values())
    a.mavlink1 = sum(v["mavlink1"] for v in src.values())
    a.mavlink2 = a.packets - a.mavlink1
    a.duration_s = t_last if a.packets else 0.0
    a.sources = {
        k: {**v, "types": dict(v["types"].most_common(8))}
        for k, v in sorted(src.items(), key=lambda kv: -kv[1]["packets"])
    }
    a.findings = _findings(a, c)
    return a


def _f(code: str, sev: Severity, title: str, desc: str, rec: str, **kw: Any) -> Finding:
    return Finding(
        analyzer="tlog_audit",
        code=code,
        severity=sev,
        title=title,
        description=desc,
        recommendation=rec,
        category="security",
        **kw,
    )


def _findings(a: TlogAudit, c: dict[str, Any]) -> list[Finding]:
    out: list[Finding] = []
    if a.packets == 0:
        return [
            _f(
                "SEC_TLOG_EMPTY",
                Severity.INFO,
                "Telemetri logunda MAVLink paketi yok",
                "Dosyada çözülebilen MAVLink paketi bulunamadı.",
                "Dosyanın bir .tlog (Mission Planner / QGroundControl telemetri kaydı) olduğundan emin olun.",
            )
        ]
    vehicle_ids = set(a.vehicles)
    # ---------------------------------------------------------------- imzalama
    if a.mavlink2 and a.signed == 0:
        out.append(
            _f(
                "SEC_TLOG_UNSIGNED",
                Severity.WARNING,
                "MAVLink imzalama kullanılmıyor",
                f"{a.mavlink2} MAVLink2 paketinin hiçbiri imzalı değil. Telsiz frekansına erişen biri araca "
                "komut, mod değişikliği veya görev gönderebilir; araç bunu meşru GCS'den ayıramaz.",
                f"MAVLink2 imzalamayı açın (ArduPilot: {SIGNING_ARDUPILOT}; PX4: {SIGNING_PX4}). Telemetri "
                "telsizinde de şifreleme (ör. RFD900 AES, SiK 'encryption') açın.",
                metrics={"mavlink2_packets": a.mavlink2},
            )
        )
    elif a.signed and a.signed < a.mavlink2:
        unsigned_cmds = [x for x in a.commands if not x["signed"]]
        frac_unsigned = 1 - a.signed_fraction
        sev = Severity.CRITICAL if unsigned_cmds else Severity.WARNING
        desc = (
            f"Paketlerin %{a.signed_fraction * 100:.0f} kadarı imzalı, %{frac_unsigned * 100:.0f} kadarı imzasız. İmzalama açık "
            "ama zorunlu değilse imzasız paketler de kabul edilir; saldırgan imzasız komutla araca erişebilir."
        )
        if unsigned_cmds:
            desc += f" İmzasız {len(unsigned_cmds)} komut var: " + "; ".join(
                f"{fmt_time(x['t'])} {x['source']} → {x['what']}" for x in unsigned_cmds[:5]
            )
        out.append(
            _f(
                "SEC_TLOG_MIXED_SIGNING",
                sev,
                "İmzalı akış içinde imzasız paketler",
                desc + ".",
                "İmzasız paketlerin kaynağını bulun (aşağıdaki kaynak tablosu). ArduPilot'ta imzasız paketleri "
                "reddetmek için tüm GCS'lere anahtar kurun; USB dışındaki bağlantılarda imzasız erişime izin vermeyin.",
                metrics={"signed_fraction": a.signed_fraction, "unsigned_commands": len(unsigned_cmds)},
            )
        )
    if a.mavlink1:
        frac = a.mavlink1 / a.packets
        if frac > float(c.get("tlog_mavlink1_min_fraction", 0.01)):
            out.append(
                _f(
                    "SEC_TLOG_MAVLINK1",
                    Severity.INFO,
                    "MAVLink1 paketleri var",
                    f"Paketlerin %{frac * 100:.0f} kadarı MAVLink1. MAVLink1 paketleri imzalanamaz; ArduPilot'ta "
                    "imzalama açık olsa bile MAVLink1 portları korumasız kalır.",
                    "Telemetri portlarını MAVLink2'ye alın (ArduPilot: SERIALn_PROTOCOL=2; PX4: MAV_PROTO_VER=2).",
                    metrics={"mavlink1_fraction": frac},
                )
            )
    # ---------------------------------------------------------------- komut kaynakları
    cmd_sources = Counter(x["source"] for x in a.commands)
    gcs_sources = {k for k in cmd_sources if int(k.split("/")[0]) in a.gcs}
    unknown = {
        k: n
        for k, n in cmd_sources.items()
        if k not in gcs_sources and int(k.split("/")[0]) not in vehicle_ids
    }
    if unknown:
        first = {k: next(x for x in a.commands if x["source"] == k) for k in unknown}
        out.append(
            _f(
                "SEC_TLOG_UNKNOWN_SOURCE",
                Severity.CRITICAL,
                "Kimliği bilinmeyen kaynaktan komut",
                "GCS heartbeat'i göndermeyen ve araç olmayan kaynaklardan komut geldi: "
                + "; ".join(
                    f"{k} ({n} komut, ilki {fmt_time(first[k]['t'])} {first[k]['what']})"
                    for k, n in unknown.items()
                )
                + ". Bu, telsiz bağlantısına sızan bir verici veya yanlış yapılandırılmış bir yardımcı bilgisayar "
                "olabilir.",
                "Bu sistem kimliğinin hangi cihaza ait olduğunu doğrulayın. Tanımıyorsanız MAVLink imzalamayı açın, "
                "telsiz şifrelemesini etkinleştirin ve uçuşu yetkisiz erişim olarak raporlayın.",
                t_start=min(first[k]["t"] for k in unknown),
                metrics={"unknown_sources": unknown},
            )
        )
    gcs_ids = {int(k.split("/")[0]) for k in gcs_sources}
    if len(gcs_ids) > 1:
        out.append(
            _f(
                "SEC_TLOG_MULTIPLE_GCS",
                Severity.WARNING,
                "Birden fazla yer istasyonu komut gönderdi",
                f"{len(gcs_ids)} farklı GCS sistem kimliği ({', '.join(map(str, sorted(gcs_ids)))}) araca komut gönderdi: "
                + ", ".join(f"{k}: {n}" for k, n in cmd_sources.items() if k in gcs_sources)
                + ".",
                "Tüm GCS'lerin ekibinize ait olduğunu doğrulayın. Tek operatör çalışıyorsanız ikinci kimlik yetkisiz "
                "bir istasyon olabilir.",
                metrics={"gcs_ids": sorted(gcs_ids)},
            )
        )
    critical_cmds = [
        x
        for x in a.commands
        if any(k in x["what"] for k in ("DO_FLIGHTTERMINATION", "PREFLIGHT_REBOOT", "SETUP_SIGNING"))
    ]
    if critical_cmds:
        out.append(
            _f(
                "SEC_TLOG_CRITICAL_CMD",
                Severity.WARNING,
                "Kritik komut gönderildi",
                "Uçuşu sonlandırma / yeniden başlatma / imza anahtarı komutları: "
                + "; ".join(f"{fmt_time(x['t'])} {x['source']} → {x['what']}" for x in critical_cmds[:6])
                + ".",
                "Bu komutların bilinçli gönderildiğini doğrulayın.",
                t_start=critical_cmds[0]["t"],
            )
        )
    params = [x for x in a.commands if x["what"].startswith("PARAM_SET")]
    if params:
        out.append(
            _f(
                "SEC_TLOG_PARAM_SET",
                Severity.INFO,
                f"Telemetri üzerinden {len(params)} parametre değişikliği",
                "; ".join(
                    f"{fmt_time(x['t'])} {x['what'].split(':', 1)[1]} ({x['source']})" for x in params[:8]
                )
                + (" ..." if len(params) > 8 else ""),
                "Uçuş sırasında yapılan değişikliklerin bilinçli olduğunu doğrulayın.",
                metrics={"param_sets": len(params)},
            )
        )
    return out
