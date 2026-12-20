"""Mod değişikliği analizi: RC girişi olmadan mod değişimi, neden uyuşmazlığı, failsafe'siz dönüş."""

from __future__ import annotations

from typing import Any

import numpy as np

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import fmt_time, in_intervals
from fla.models import Finding, FlightLog, Severity
from fla.tables import PX4_RETURN_STATES, RETURN_MODES

AUTO_REASONS = {"MISSION_END", "MISSION_CMD", "THROW_COMPLETE", "FLIP_COMPLETE", "BRAKE_TIMEOUT", "AVOIDANCE",
                "AVOIDANCE_RECOVERY", "AUTO_RTL_EXIT", "INITIALISED", "STARTUP"}  # fmt: skip


class ModeChangeAnalyzer(BaseAnalyzer):
    name = "mode_changes"
    title_tr = "Mod değişiklikleri"
    required = []
    category = "security"
    order = 220

    def can_run(self, log: FlightLog) -> bool:
        return any(e.get("type") == "mode" for e in log.events)

    def _rc_changed(self, log: FlightLog, t: float, tol: float) -> bool | None:
        """Bir mod anahtarı kanalı ``t`` ± ``tol`` içinde değişti mi? (veri yoksa None)

        ArduPilot'ta tek mod kanalı (FLTMODE_CH) vardır. PX4'te mod kanalının yanında ayrı RTL, loiter,
        offboard, kill vb. anahtarlar da mod değiştirir (RC_MAP_*_SW); hepsine bakılır.
        """
        rc = log.rcin
        if rc is None:
            return None
        chans = {int(log.params.get("FLTMODE_CH", log.params.get("RC_MAP_FLTMODE", 5)) or 5)}
        chans |= {
            int(v)
            for k, v in log.params.items()
            if k.startswith("RC_MAP_") and (k.endswith("_SW") or k == "RC_MAP_FLTMODE") and v and int(v) > 0
        }
        seen = False
        for ch in sorted(chans):
            col = f"c{ch}"
            if col not in rc:
                continue
            s = rc[col]
            win = s[(s.index >= t - tol - 0.5) & (s.index <= t + tol)]
            if len(win) < 2:
                continue
            seen = True
            if float(win.max()) - float(win.min()) > 50:
                return True
        return False if seen else None

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        c = self.section(cfg, "security")
        tol = float(c.get("rc_mode_change_tolerance_s", 1.0))
        armed = log.armed_intervals()
        modes = [e for e in log.events if e.get("type") == "mode"]
        failsafe_t = [e["t"] for e in log.events if e.get("type") in ("failsafe", "crash")]
        out: list[Finding] = []
        external: list[dict[str, Any]] = []
        mismatch: list[dict[str, Any]] = []
        returns: list[dict[str, Any]] = []
        prev_mode = None
        for e in modes:
            mode = str(e.get("mode"))
            if mode == prev_mode:
                continue
            prev_mode = mode
            if not in_intervals(np.array([e["t"]]), armed)[0]:
                continue
            if e["t"] < 1.0:
                continue  # log açılışında yazılan başlangıç modu: değişiklik değil
            rname = e.get("reason_name")
            if e.get("failsafe") or any(abs(e["t"] - tf) < 3 for tf in failsafe_t):
                continue
            if rname in AUTO_REASONS:
                continue
            rc = self._rc_changed(log, float(e["t"]), tol)
            if rname == "RC_COMMAND":
                if rc is False:
                    mismatch.append(e)
                continue
            if rc is True and rname in (None, "UNKNOWN"):
                continue  # PX4 / neden bilinmiyor ama RC değişti → pilot
            if rc is None and rname in (None, "UNKNOWN"):
                continue  # ne neden kaydı ne kumanda verisi var: kanıt yok, alarm verme
            external.append(e)
            if mode in RETURN_MODES or mode in PX4_RETURN_STATES:
                returns.append(e)

        if external:
            desc = "; ".join(
                f"{fmt_time(e['t'])} → {e['mode']} ({e.get('reason_text') or 'neden kaydı yok'})"
                for e in external[:6]
            )
            out.append(
                self.finding(
                    "SEC_MODE_NO_RC",
                    Severity.WARNING,
                    "Kumanda girişi olmadan mod değişikliği",
                    f"Uçuş sırasında kumanda mod anahtarı değişmeden {len(external)} mod değişikliği oldu: {desc}. "
                    f"Bu değişiklikler GCS, companion computer veya başka bir MAVLink kaynağından gelmiş olmalı.",
                    "Mod değişikliklerinin ekibinizin GCS'inden bilinçli yapıldığını doğrulayın. Yetkisiz "
                    "telemetri erişimine karşı MAVLink2 imzalama kullanın ve telemetri telsizinde şifrelemeyi açın.",
                    t_start=external[0]["t"] - 2,
                    t_end=external[-1]["t"] + 2,
                    metrics={"external_mode_changes": len(external)},
                    plot_hint=["timeline"],
                )
            )
        if returns:
            out.append(
                self.finding(
                    "SEC_RETURN_NO_FAILSAFE",
                    Severity.INFO,
                    "Failsafe olmadan RTL/LAND'e geçiş",
                    "Failsafe kaydı olmadan dışarıdan gelen komutla dönüş/iniş moduna geçildi: "
                    + "; ".join(f"{fmt_time(e['t'])} {e['mode']}" for e in returns[:4])
                    + ".",
                    "Komutun kaynağını GCS kayıtlarıyla (tlog) karşılaştırın.",
                    t_start=returns[0]["t"] - 2,
                    plot_hint=["timeline"],
                )
            )
        if mismatch:
            out.append(
                self.finding(
                    "SEC_MODE_REASON_MISMATCH",
                    Severity.WARNING,
                    "Mod değişikliği nedeni ile RC verisi uyuşmuyor",
                    f"{len(mismatch)} mod değişikliği 'kumanda komutu' olarak kaydedildi ancak mod anahtarı "
                    "kanalında değişim görülmedi: "
                    + "; ".join(f"{fmt_time(e['t'])} {e['mode']}" for e in mismatch[:4])
                    + ".",
                    "FLTMODE_CH ayarını kontrol edin; RC override (MAVLink RC_CHANNELS_OVERRIDE) kullanılmış olabilir.",
                    t_start=mismatch[0]["t"] - 2,
                    plot_hint=["timeline"],
                )
            )
        return out
