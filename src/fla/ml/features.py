"""Uçuş logundan pencere tabanlı öznitelik çıkarımı (ML anomali tespiti için).

Yaklaşım:
  1. Kanallar havada geçen süre boyunca 10 Hz düzgün ızgaraya taşınır.
  2. Araca/konuma göre seviyesi değişen kanallar (gaz, akım, manyetik alan
     şiddeti, uydu sayısı, Vcc...) uçuşun kendi medyanına göre normalize edilir;
     böylece model "bu araç için olağan dışı" değişimleri arar.
  3. ``window_s`` saniyelik, ``step_s`` adımlı pencerelerde her kanal için
     ortalama, standart sapma ve mutlak maksimum hesaplanır.

Bir kanal logda yoksa sütunu NaN olur; model eğitimdeki medyanla doldurur.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fla.analyzers.battery import estimate_cells, voltage_is_noise
from fla.analyzers.util import airborne_intervals, altitude_series, interp_to, throttle_series, wrap180
from fla.models import FlightLog

# 2: titreşim otopilot eşiğine göre birimsiz
# 3: hedef eğim araç yönünde, PX4 motorları kontrol çıkışından, GPS hızı yatay bileşenlerden, gürültülü voltaj kanal dışı
FEATURE_VERSION = 3
GRID_HZ = 10.0

# kanal adı → Türkçe açıklama (bulgu metinlerinde "en çok sapan" kanalları anlatmak için)
CHANNELS: dict[str, str] = {
    "att_err_roll": "roll takip hatası",
    "att_err_pitch": "pitch takip hatası",
    "att_err_yaw": "yaw takip hatası",
    "rate_roll": "roll açısal hızı",
    "rate_pitch": "pitch açısal hızı",
    "vibe_x": "X titreşimi",
    "vibe_y": "Y titreşimi",
    "vibe_z": "Z titreşimi",
    "clip_rate": "ivmeölçer kırpılması",
    "mot_spread": "motorlar arası fark",
    "thr_rel": "gaz (uçuş ortalamasına göre)",
    "cell_v_rate": "hücre voltajı değişim hızı",
    "current_rel": "akım (uçuş ortalamasına göre)",
    "gps_step": "GPS konum sıçraması",
    "gps_speed": "GPS hızı",
    "nsats_rel": "uydu sayısı değişimi",
    "hdop": "HDOP",
    "fix_bad": "GPS fix kaybı",
    "ekf_max": "EKF inovasyon oranı",
    "vcc_rel": "kart voltajı sapması",
    "mag_rel": "manyetik alan şiddeti sapması",
    "climb_rate": "dikey hız",
}
STATS = ("mean", "std", "absmax")


def stack_flights(feats: list[WindowFeatures]) -> tuple[np.ndarray, np.ndarray]:
    """Uçuşların pencerelerini alt alta koyar: (öznitelikler, her pencerenin uçuş numarası)."""
    X = np.vstack([w.X for w in feats])
    return X, np.repeat(np.arange(len(feats)), [len(w.X) for w in feats])


def feature_names() -> list[str]:
    return [f"{c}__{s}" for c in CHANNELS for s in STATS]


@dataclass
class WindowFeatures:
    t: np.ndarray  # pencere merkez zamanları (s)
    X: np.ndarray  # (n_pencere, n_öznitelik)
    names: list[str]

    @property
    def empty(self) -> bool:
        return len(self.t) == 0


def _col(df: pd.DataFrame | None, name: str) -> pd.Series | None:
    if df is None or name not in df.columns:
        return None
    s = df[name].astype(float)
    return s if s.notna().any() else None


def channel_grid(flight: FlightLog, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Havada geçen süre için 10 Hz kanal tablosu (index: zaman)."""
    ivs = airborne_intervals(flight, cfg)
    if not ivs:
        return pd.DataFrame(columns=list(CHANNELS))
    grid = np.concatenate([np.arange(a, b, 1.0 / GRID_HZ) for a, b in ivs])
    out: dict[str, np.ndarray] = {}
    nan = np.full(len(grid), np.nan)

    def put(name: str, s: pd.Series | None, transform: Any = None) -> None:
        if s is None or s.dropna().empty:
            out[name] = nan
            return
        v = interp_to(s, grid)
        out[name] = transform(v) if transform else v

    a = flight.attitude
    if a is not None:
        for ax in ("roll", "pitch"):
            act, des = _col(a, ax), _col(a, f"des_{ax}")
            put(f"att_err_{ax}", (des - act).abs() if act is not None and des is not None else None)
            if act is not None:
                tt = act.index.to_numpy(dtype=float)
                rate = np.gradient(act.to_numpy(), tt) if len(tt) > 2 else np.zeros(len(tt))
                put(f"rate_{ax}", pd.Series(np.abs(rate), index=act.index).clip(upper=720))
            else:
                out[f"rate_{ax}"] = nan
        yaw, dyaw = _col(a, "yaw"), _col(a, "des_yaw")
        put("att_err_yaw", pd.Series(np.abs(wrap180(dyaw - yaw)), index=yaw.index) if yaw is not None and dyaw is not None
            else None)  # fmt: skip
    v = flight.vibration
    # Titreşim, otopilotun kendi uyarı eşiğine bölünerek birimsizleştirilir: PX4 metriği (filtrelenmiş
    # sensor_combined) ArduPilot VIBE'dan ~3 kat düşük ölçeklidir; böylece iki otopilotun uçuşları tek
    # modelde karşılaştırılabilir.
    vc = (cfg or {}).get("vibration", {}) or {}
    vwarn = float(vc.get("px4_warn", 10.0) if flight.autopilot == "px4" else vc.get("warn", 30.0)) or 1.0
    for ax in "xyz":
        put(f"vibe_{ax}", _col(v, f"vibe_{ax}"), lambda x: x / vwarn)
    clips = [c for c in ("clip_0", "clip_1", "clip_2") if v is not None and c in v.columns]
    if clips and v is not None:
        cs = v[clips].sum(axis=1).astype(float)
        tt = cs.index.to_numpy(dtype=float)
        rate = np.clip(np.gradient(cs.to_numpy(), tt), 0, None) if len(tt) > 2 else np.zeros(len(tt))
        put("clip_rate", pd.Series(rate, index=cs.index))
    else:
        out["clip_rate"] = nan

    m = flight.motors
    if m is not None and m.shape[1] >= 2:
        pmin, pmax = flight.motor_pwm_range
        norm = (m - pmin) / max(pmax - pmin, 1.0)
        put("mot_spread", norm.std(axis=1))
    else:
        out["mot_spread"] = nan
    thr = throttle_series(flight)
    put("thr_rel", thr, lambda x: x - np.nanmedian(x))

    b = flight.battery
    volt = _col(b, "voltage")
    if volt is not None and not voltage_is_noise(volt, cfg or {}):
        vs = (volt / (estimate_cells(flight, cfg or {}) or 1)).rolling(5, center=True, min_periods=1).mean()
        tt = vs.index.to_numpy(dtype=float)
        rate = np.gradient(vs.to_numpy(), tt) if len(tt) > 2 else np.zeros(len(tt))
        put("cell_v_rate", pd.Series(rate, index=vs.index).clip(-1, 1))
    else:
        out["cell_v_rate"] = nan
    cur = _col(b, "current")
    put("current_rel", cur, lambda x: (x - np.nanmedian(x)) / max(float(np.nanmedian(np.abs(x))), 1.0))

    g = flight.gps
    if g is not None and "lat" in g.columns:
        lat, lon = g["lat"].to_numpy(dtype=float), g["lon"].to_numpy(dtype=float)
        tt = g.index.to_numpy(dtype=float)
        dn = np.diff(lat, prepend=np.nan) * 111_320.0
        de = (
            np.diff(lon, prepend=np.nan)
            * 111_320.0
            * np.cos(np.radians(np.nanmedian(lat) if np.isfinite(lat).any() else 0))
        )
        dt = np.diff(tt, prepend=np.nan)
        dt[dt <= 0] = np.nan
        step_speed = np.hypot(dn, de) / dt
        spd = g["speed"].to_numpy(dtype=float) if "speed" in g.columns else np.zeros(len(tt))
        put("gps_step", pd.Series(np.abs(step_speed - spd), index=g.index).clip(upper=200))
        put("gps_speed", _col(g, "speed"))
        put("nsats_rel", _col(g, "nsats"), lambda x: x - np.nanmedian(x))
        put("hdop", _col(g, "hdop"))
        fx = _col(g, "fix_type")
        bad = (fx < 3).astype(float) if fx is not None else (g["lat"].isna()).astype(float)
        put("fix_bad", bad)
    else:
        for c in ("gps_step", "gps_speed", "nsats_rel", "hdop", "fix_bad"):
            out[c] = nan
    e = flight.ekf
    if e is not None:
        cols = [c for c in ("vel_ratio", "pos_ratio", "hgt_ratio", "mag_ratio") if c in e.columns]
        put("ekf_max", e[cols].max(axis=1) if cols else None)
    else:
        out["ekf_max"] = nan
    put("vcc_rel", _col(flight.power, "vcc"), lambda x: x - np.nanmedian(x))
    mg = flight.mag
    if mg is not None and {"mag_x", "mag_y", "mag_z"} <= set(mg.columns):
        fs = np.sqrt(mg["mag_x"] ** 2 + mg["mag_y"] ** 2 + mg["mag_z"] ** 2)
        put("mag_rel", fs, lambda x: x / max(float(np.nanmedian(x)), 1e-6) - 1.0)
    else:
        out["mag_rel"] = nan
    cr = _col(flight.ctun, "climb_rate")
    if cr is None:
        alt = altitude_series(flight)
        if alt is not None and len(alt) > 3:
            tt = alt.index.to_numpy(dtype=float)
            cr = pd.Series(np.gradient(alt.to_numpy(dtype=float), tt), index=alt.index)
    put("climb_rate", cr)
    return pd.DataFrame({c: out.get(c, nan) for c in CHANNELS}, index=pd.Index(grid, name="t"))


def window_features(
    flight: FlightLog,
    cfg: dict[str, Any] | None = None,
    window_s: float | None = None,
    step_s: float | None = None,
) -> WindowFeatures:
    mcfg = (cfg or {}).get("ml", {})
    window_s = float(window_s or mcfg.get("window_s", 2.0))
    step_s = float(step_s or mcfg.get("step_s", 1.0))
    grid = channel_grid(flight, cfg)
    names = feature_names()
    if grid.empty:
        return WindowFeatures(np.empty(0), np.empty((0, len(names))), names)
    t = grid.index.to_numpy(dtype=float)
    V = grid.to_numpy(dtype=float)
    w = max(2, round(window_s * GRID_HZ))
    centers, rows = [], []
    # Havada geçen ayrık aralıklar arasında boşluk olabilir: her pencerenin tamamı aynı aralıkta olmalı
    gaps = np.where(np.diff(t) > 1.5 / GRID_HZ)[0] + 1
    segments = np.split(np.arange(len(t)), gaps)
    step = max(1, round(step_s * GRID_HZ))
    with np.errstate(all="ignore"):
        for seg in segments:
            for i0 in range(seg[0], seg[-1] - w + 2, step):
                blk = V[i0 : i0 + w]
                allnan = np.all(np.isnan(blk), axis=0)
                blk_f = np.where(np.isnan(blk), 0.0, blk)
                cnt = np.maximum((~np.isnan(blk)).sum(axis=0), 1)
                mean = blk_f.sum(axis=0) / cnt
                std = np.sqrt(np.maximum((blk_f**2).sum(axis=0) / cnt - mean**2, 0.0))
                amax = np.abs(blk_f).max(axis=0)
                feats = np.stack([mean, std, amax], axis=1)
                feats[allnan] = np.nan
                rows.append(feats.ravel())
                centers.append(t[i0] + (w - 1) / (2 * GRID_HZ))
    if not rows:
        return WindowFeatures(np.empty(0), np.empty((0, len(names))), names)
    return WindowFeatures(np.asarray(centers), np.vstack(rows), names)
