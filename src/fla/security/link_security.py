"""Telemetri bağlantısı yapılandırması: MAVLink sürümü ve imzalama (uçuş logundaki parametrelerden).

Uçuş logu paketlerin imzalı olup olmadığını göstermez (bunun için ``fla tlog``). Ancak parametreler
bağlantının imzalanabilir olup olmadığını söyler:

* ArduPilot: ``SERIALn_PROTOCOL=1`` MAVLink1 demektir; MAVLink1 imzalanamaz.
* PX4: ``MAV_SIGN_CFG=0`` imzalama kapalı, ``MAV_PROTO_VER=1`` yalnızca MAVLink1.
"""

from __future__ import annotations

from typing import Any

from fla.analyzers.base import BaseAnalyzer
from fla.models import Finding, FlightLog, Severity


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
                        "MAV_SIGN_CFG=1 (USB dışındaki bağlantılarda imza zorunlu) yapın ve GCS'ye anahtar kurun. "
                        "Telemetri telsizinde şifrelemeyi açın.",
                        metrics={"MAV_SIGN_CFG": int(sign)},
                    )
                )
            ver = p.get("MAV_PROTO_VER")
            if ver is not None and int(ver) == 1:
                out.append(self._mavlink1(["MAV_PROTO_VER=1"]))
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
                out.append(self._mavlink1([f"{k}=1" for k in ports], _ap_lacks_mavlink2(log)))
        return out

    def _mavlink1(self, where: list[str], old_firmware: bool = False) -> Finding:
        rec = (
            "Bu donanım yazılımı MAVLink2 ve imzalamayı desteklemiyor (Copter 3.5, Plane 3.8, Rover 3.2 ve sonrası "
            "gerekir): güncelleyin, ardından SERIALn_PROTOCOL=2 yapıp imzalamayı açın."
            if old_firmware
            else "Telemetri portlarını MAVLink2'ye alın (ArduPilot: SERIALn_PROTOCOL=2; PX4: MAV_PROTO_VER=2) ve "
            "MAVLink imzalamayı açın."
        )
        return self.finding(
            "SEC_MAVLINK1_LINK",
            Severity.INFO,
            "Telemetri MAVLink1 ile yapılandırılmış",
            f"{', '.join(where)}: bu bağlantılar MAVLink1 kullanır. MAVLink1 paketleri imzalanamaz; imzalama "
            "açılsa bile bu kanallar korumasız kalır.",
            rec
            + " Paketlerin gerçekten imzalı olup olmadığını görmek için GCS'nin .tlog kaydını fla tlog ile "
            "denetleyin.",
            metrics={"links": where, "firmware_without_mavlink2": old_firmware},
        )


def _ap_lacks_mavlink2(log: FlightLog) -> bool:
    """ArduPilot sürümü MAVLink2'den eski mi? (Copter < 3.5, Plane < 3.8, Rover < 3.2; bilinmiyorsa False)"""
    import re

    m = re.search(r"(Copter|Plane|Rover)\D*?(\d+)\.(\d+)", log.firmware_version or "", re.IGNORECASE)
    if not m:
        return False
    need = {"copter": (3, 5), "plane": (3, 8), "rover": (3, 2)}[m.group(1).lower()]
    return (int(m.group(2)), int(m.group(3))) < need
