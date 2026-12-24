"""Telemetri bağlantısı yapılandırması: MAVLink sürümü ve imzalama (uçuş logundaki parametrelerden).

Uçuş logu paketlerin imzalı olup olmadığını göstermez (bunun için ``fla tlog``). Ancak parametreler
bağlantının imzalanabilir olup olmadığını söyler:

* ArduPilot: ``SERIALn_PROTOCOL=1`` MAVLink1 demektir. MAVLink1 imzalanamaz ve imza anahtarı yalnızca MAVLink2
  portlarına uygulanır.
* PX4 1.16 ve öncesi: ``MAV_PROTO_VER=1`` yalnızca MAVLink1 demektir (1.17'den beri MAVLink2 görülünce yükseltilir).
* PX4: ``MAV_SIGN_CFG`` yalnızca 1.18 öncesi geliştirme sürümlerinde vardır. Yayınlanan 1.18'de imzalama
  parametreyle değil, SD karttaki anahtarla açılır; uçuş logundan görülemez.
"""

from __future__ import annotations

import re
from typing import Any

from fla.analyzers.base import BaseAnalyzer
from fla.models import Finding, FlightLog, Severity

SIGNING_ARDUPILOT = "Mission Planner → SETUP → Advanced → MAVLink Signing"
SIGNING_PX4 = "1.18 veya sonrası gerekir; anahtar yer istasyonundan SETUP_SIGNING mesajıyla yüklenir"


class LinkSecurityAnalyzer(BaseAnalyzer):
    name = "link_security"
    title_tr = "Telemetri bağlantısı yapılandırması"
    required = []
    category = "security"
    order = 230

    def can_run(self, log: FlightLog) -> bool:
        return bool(log.params)

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        p = log.params
        out: list[Finding] = []
        if log.autopilot == "px4":
            sign = p.get("MAV_SIGN_CFG")
            if sign is not None and int(sign) == 0:
                out.append(
                    self.finding(
                        "SEC_SIGNING_OFF",
                        Severity.INFO,
                        "MAVLink imzalama kapalı",
                        "MAV_SIGN_CFG=0: araç imzasız MAVLink komutlarını kabul eder. Telsiz frekansına erişen biri "
                        "araca komut gönderebilir.",
                        f"MAVLink imzalamayı açın (PX4 {SIGNING_PX4}). Telemetri telsizinde şifrelemeyi açın.",
                        metrics={"MAV_SIGN_CFG": int(sign)},
                    )
                )
            ver = p.get("MAV_PROTO_VER")
            if ver is not None and int(ver) == 1 and not _px4_upgrades_link(log):
                out.append(
                    self._mavlink1(
                        ["MAV_PROTO_VER=1"],
                        "araç gelen komutun yetkili yer istasyonundan geldiğini doğrulayamaz",
                        f"MAV_PROTO_VER=2 yapın. MAVLink imzalama için PX4 {SIGNING_PX4}.",
                    )
                )
        else:
            ports = sorted(
                k
                for k, v in p.items()
                if k.startswith("SERIAL")
                and k.endswith("_PROTOCOL")
                and k != "SERIAL0_PROTOCOL"
                and int(v) == 1
            )
            if ports:
                old = _ap_lacks_mavlink2(log)
                rec = (
                    "Bu donanım yazılımı MAVLink2 ve imzalamayı desteklemiyor (Copter 3.5, Plane 3.8, Rover 3.2 ve "
                    "sonrası gerekir): güncelleyin, ardından SERIALn_PROTOCOL=2 yapıp imzalamayı açın."
                    if old
                    else f"SERIALn_PROTOCOL=2 yapın ve MAVLink imzalamayı açın ({SIGNING_ARDUPILOT})."
                )
                effect = "imzalama açılsa bile bu kanallar korumasız kalır"
                out.append(self._mavlink1([f"{k}=1" for k in ports], effect, rec, old))
        return out

    def _mavlink1(self, where: list[str], effect: str, rec: str, old_firmware: bool = False) -> Finding:
        return self.finding(
            "SEC_MAVLINK1_LINK",
            Severity.INFO,
            "Telemetri MAVLink1 ile yapılandırılmış",
            f"{', '.join(where)}: bu bağlantılar MAVLink1 kullanır. MAVLink1 paketleri imzalanamaz; {effect}.",
            rec
            + " Paketlerin gerçekten imzalı olup olmadığını görmek için GCS'nin .tlog kaydını fla tlog ile "
            "denetleyin.",
            metrics={"links": where, "firmware_without_mavlink2": old_firmware},
        )


def _px4_upgrades_link(log: FlightLog) -> bool:
    """MAV_PROTO_VER=1 iken bağlantı MAVLink2 görünce yükseltiliyor mu? (PX4 ≥ 1.17; bilinmiyorsa False)"""
    m = re.search(r"PX4 v?(\d+)\.(\d+)", log.firmware_version or "")
    return m is not None and (int(m.group(1)), int(m.group(2))) >= (1, 17)


def _ap_lacks_mavlink2(log: FlightLog) -> bool:
    """ArduPilot sürümü MAVLink2'den eski mi? (Copter < 3.5, Plane < 3.8, Rover < 3.2; bilinmiyorsa False)"""
    m = re.search(r"(Copter|Plane|Rover)\D*?(\d+)\.(\d+)", log.firmware_version or "", re.IGNORECASE)
    if not m:
        return False
    need = {"copter": (3, 5), "plane": (3, 8), "rover": (3, 2)}[m.group(1).lower()]
    return (int(m.group(2)), int(m.group(3))) < need
