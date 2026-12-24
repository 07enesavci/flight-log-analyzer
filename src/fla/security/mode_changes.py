"""Mod değişikliği analizi: RC girişi olmadan mod değişimi, neden uyuşmazlığı, failsafe'siz dönüş."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import fmt_time, in_intervals
from fla.models import Finding, FlightLog, Severity
from fla.tables import AUTO_REASONS, PX4_RETURN_STATES, RETURN_MODES

# Mod değiştirebilen yardımcı anahtarlar: RC7_OPTION (ArduPilot ≥ 4.0), CH7_OPT (öncesi)
AUX_SWITCH = re.compile(r"^(?:RC|CH)(\d+)_OPT(?:ION)?$")


class ModeChangeAnalyzer(BaseAnalyzer):
    name = "mode_changes"
    title_tr = "Mod değişiklikleri"
    required = []
    category = "security"
    order = 220

    def can_run(self, log: FlightLog) -> bool:
        return any(e.get("type") == "mode" for e in log.events)

    def _rc_changed(self, log: FlightLog, t: float, tol: float) -> bool | None:
        """Mod değiştirebilen bir kanal ``t`` ± ``tol`` içinde değişti mi? (kanal verisi eksikse None)

        ArduPilot'ta mod kanalı (FLTMODE_CH, rover'da MODE_CH) ve işlev atanmış yardımcı anahtarlar
        (RCx_OPTION); PX4'te mod kanalı ve ayrı RTL, loiter, offboard vb. anahtarlar (RC_MAP_*_SW).
        """
        rc = log.rcin
        if rc is None:
            return None
        mode_ch = next(
            (log.params[p] for p in ("FLTMODE_CH", "MODE_CH", "RC_MAP_FLTMODE") if p in log.params), 5
        )
        chans = {int(mode_ch or 5)}
        chans |= {int(m.group(1)) for k, v in log.params.items() if v and (m := AUX_SWITCH.match(k))}
        chans |= {
            int(v)
            for k, v in log.params.items()
            if k.startswith("RC_MAP_") and (k.endswith("_SW") or k == "RC_MAP_FLTMODE") and v and int(v) > 0
        }
        seen, missing = False, False
        for ch in sorted(chans):
            col = f"c{ch}"
            if col not in rc:
                missing = True
                continue
            s = rc[col]
            win = s[(s.index >= t - tol - 0.5) & (s.index <= t + tol)]
            if len(win) < 2:
                continue
            seen = True
            if float(win.max()) - float(win.min()) > 50:
                return True
        return False if seen and not missing else None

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
        prev_mode = (
            str(modes[0].get("mode")) if modes else None
        )  # ilk kayıt log başındaki durumdur, değişiklik değil
        for e in modes[1:]:
            mode = str(e.get("mode"))
            if mode == prev_mode:
                continue
            prev_mode = mode
            if not in_intervals(np.array([e["t"]]), armed)[0]:
                continue
            rname = e.get("reason_name")
            if e.get("failsafe") or any(abs(e["t"] - tf) < 3 for tf in failsafe_t):
                continue
            if e.get("reason") in AUTO_REASONS or rname == "NOT_COMMANDED":
                continue  # otopilotun kararı veya PX4 komut kaydına göre MAVLink'ten gelmeyen değişiklik
            rc = self._rc_changed(log, float(e["t"]), tol)
            if rname == "AUX_FUNCTION" and rc is not False:
                continue  # yardımcı anahtar; hiçbir anahtar oynamadıysa MAVLink DO_AUX_FUNCTION komutudur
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
                    t_start=external[0]["t"],
                    t_end=external[-1]["t"] if len(external) > 1 else None,
                    context_s=2.0,
                    metrics={"external_mode_changes": len(external)},
                    plot_hint=["overview"],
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
                    t_start=returns[0]["t"],
                    context_s=2.0,
                    plot_hint=["overview"],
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
                    t_start=mismatch[0]["t"],
                    context_s=2.0,
                    plot_hint=["overview"],
                )
            )
        return out
