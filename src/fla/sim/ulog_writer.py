"""PX4 ULog (.ulg) yazıcı — sentetik test logları için.

Format: https://docs.px4.io/main/en/dev_log/ulog_file_format.html
Üretilen dosyalar ``pyulog`` ve PX4 Flight Review ile okunabilir.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

from fla.sim.flight import SimFlight, _decimate

MAGIC = b"ULog\x01\x12\x35"
TYPE_CODES = {
    "int8_t": "b", "uint8_t": "B", "int16_t": "h", "uint16_t": "H", "int32_t": "i", "uint32_t": "I",
    "int64_t": "q", "uint64_t": "Q", "float": "f", "double": "d", "bool": "?", "char": "c",
}  # fmt: skip


class ULogWriter:
    def __init__(self, start_us: int = 0) -> None:
        self.start_us = start_us
        self._formats: dict[str, list[tuple[str, str, int]]] = {}
        self._info: list[bytes] = []
        self._params: list[bytes] = []
        self._data: list[tuple[int, int, bytes]] = []  # (timestamp, order, message bytes)
        self._msg_ids: dict[str, int] = {}
        self._order = 0

    @staticmethod
    def _msg(mtype: str, payload: bytes) -> bytes:
        return struct.pack("<HB", len(payload), ord(mtype)) + payload

    def add_format(self, name: str, fields: list[tuple[str, str]]) -> None:
        """``fields``: (tip, ad) listesi; tip "float" veya "float[4]" biçiminde. İlk alan timestamp olmalı."""
        parsed = []
        for typ, fname in fields:
            n = 1
            if "[" in typ:
                typ, rest = typ.split("[")
                n = int(rest.rstrip("]"))
            parsed.append((typ, fname, n))
        self._formats[name] = parsed

    def _key(self, typ: str, name: str) -> bytes:
        return typ.encode() + b" " + name.encode()

    def add_info(self, key: str, value: str | int | float) -> None:
        if isinstance(value, str):
            raw = value.encode()
            k = self._key(f"char[{len(raw)}]", key)
        elif isinstance(value, float):
            raw, k = struct.pack("<f", value), self._key("float", key)
        else:
            raw, k = struct.pack("<q", value), self._key("int64_t", key)
        self._info.append(self._msg("I", struct.pack("<B", len(k)) + k + raw))

    def add_param(self, name: str, value: float, ts: int | None = None) -> None:
        if float(value).is_integer() and abs(value) < 2**31 and not name.endswith(("_P", "_I", "_D")):
            k, raw = self._key("int32_t", name), struct.pack("<i", int(value))
        else:
            k, raw = self._key("float", name), struct.pack("<f", float(value))
        msg = self._msg("P", struct.pack("<B", len(k)) + k + raw)
        if ts is None:
            self._params.append(msg)
        else:  # uçuş sırasında değişen parametre: veri bölümünde
            self._data.append((ts, self._next(), msg))

    def _next(self) -> int:
        self._order += 1
        return self._order

    def subscribe(self, name: str, multi_id: int = 0) -> int:
        key = f"{name}#{multi_id}"
        if key not in self._msg_ids:
            self._msg_ids[key] = len(self._msg_ids)
        return self._msg_ids[key]

    def add_data(self, name: str, columns: dict[str, Any], multi_id: int = 0) -> None:
        """Sütun yönelimli veri ekler. ``columns['timestamp']`` µs dizisi; dizi alanları (n, k) şeklinde."""
        msg_id = self.subscribe(name, multi_id)
        fmt = self._formats[name]
        ts = np.asarray(columns["timestamp"], dtype=np.int64)
        n = len(ts)
        struct_fmt = "<" + "".join(f"{cnt}{TYPE_CODES[t]}" if cnt > 1 else TYPE_CODES[t] for t, _, cnt in fmt)
        packer = struct.Struct(struct_fmt)
        cols = []
        for typ, fname, cnt in fmt:
            v = columns.get(fname, 0)
            arr = np.asarray(v)
            if arr.ndim == 0:
                arr = np.full((n, cnt) if cnt > 1 else n, arr)
            cols.append((typ, cnt, arr))
        for i in range(n):
            vals: list[Any] = []
            for typ, cnt, arr in cols:
                if cnt > 1:
                    row = arr[i]
                    vals.extend(_cast(typ, x) for x in row)
                else:
                    vals.append(_cast(typ, arr[i]))
            payload = struct.pack("<H", msg_id) + packer.pack(*vals)
            self._data.append((int(ts[i]), self._next(), self._msg("D", payload)))

    def add_logging(self, ts: int, level: int, text: str) -> None:
        payload = struct.pack("<BQ", ord(str(level)), ts) + text.encode()
        self._data.append((ts, self._next(), self._msg("L", payload)))

    def to_bytes(self) -> bytes:
        out = bytearray(MAGIC + b"\x01" + struct.pack("<Q", self.start_us))
        out += self._msg("B", bytes(8) + bytes(8) + bytes(24))
        for name, fields in self._formats.items():
            spec = name + ":" + "".join(f"{t}[{c}] {f};" if c > 1 else f"{t} {f};" for t, f, c in fields)
            out += self._msg("F", spec.encode())
        for m in self._info:
            out += m
        for m in self._params:
            out += m
        for key, mid in self._msg_ids.items():
            name, multi = key.rsplit("#", 1)
            out += self._msg("A", struct.pack("<BH", int(multi), mid) + name.encode())
        for _, _, m in sorted(self._data, key=lambda x: (x[0], x[1])):
            out += m
        return bytes(out)

    def write(self, path: str | Path, truncate_bytes: int = 0) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_bytes()
        if truncate_bytes:
            data = data[:-truncate_bytes]
        p.write_bytes(data)
        return p


def _cast(typ: str, x: Any) -> Any:
    if typ in ("float", "double"):
        return float(x)
    if typ == "bool":
        return bool(x)
    if typ == "char":
        return bytes([int(x) & 0xFF])
    return int(x)


def _quat(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    r, p, y = np.radians(roll) / 2, np.radians(pitch) / 2, np.radians(yaw) / 2
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    yy = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.stack([w, x, yy, z], axis=1)


PX4_NAV = {"STABILIZE": 15, "ALT_HOLD": 1, "LOITER": 2, "POSHOLD": 2, "AUTO": 3, "RTL": 5, "LAND": 18}


def write_ulg(sim: SimFlight, path: str, truncate_bytes: int | None = None) -> str:
    """Simülasyonu PX4 ULog olarak yazar."""
    d = sim.data
    cfg = sim.cfg
    w = ULogWriter(start_us=0)
    us = lambda tt: (np.asarray(tt) * 1e6).astype(np.int64) + 1_000_000  # noqa: E731

    w.add_format("vehicle_attitude", [("uint64_t", "timestamp"), ("float[4]", "q")])
    w.add_format("vehicle_attitude_setpoint", [("uint64_t", "timestamp"), ("float[4]", "q_d"),
                                               ("float[3]", "thrust_body")])  # fmt: skip
    w.add_format("sensor_gps", [
        ("uint64_t", "timestamp"), ("uint64_t", "time_utc_usec"), ("int32_t", "lat"), ("int32_t", "lon"),
        ("int32_t", "alt"), ("float", "eph"), ("float", "epv"), ("float", "hdop"), ("float", "vdop"),
        ("float", "vel_m_s"), ("float", "vel_d_m_s"), ("float", "cog_rad"), ("uint8_t", "fix_type"),
        ("uint8_t", "satellites_used"),
    ])  # fmt: skip
    w.add_format("battery_status", [("uint64_t", "timestamp"), ("float", "voltage_v"), ("float", "current_a"),
                                    ("float", "discharged_mah"), ("float", "remaining"), ("float", "temperature"),
                                    ("uint8_t", "cell_count")])  # fmt: skip
    w.add_format(
        "actuator_outputs", [("uint64_t", "timestamp"), ("uint32_t", "noutputs"), ("float[16]", "output")]
    )
    w.add_format("sensor_combined", [("uint64_t", "timestamp"), ("float[3]", "gyro_rad"),
                                     ("float[3]", "accelerometer_m_s2")])  # fmt: skip
    w.add_format("vehicle_magnetometer", [("uint64_t", "timestamp"), ("float[3]", "magnetometer_ga")])
    w.add_format("estimator_status", [("uint64_t", "timestamp"), ("float", "vel_test_ratio"),
                                      ("float", "pos_test_ratio"), ("float", "hgt_test_ratio"),
                                      ("float", "mag_test_ratio")])  # fmt: skip
    w.add_format("system_power", [("uint64_t", "timestamp"), ("float", "voltage5v_v")])
    w.add_format("vehicle_status", [("uint64_t", "timestamp"), ("uint8_t", "arming_state"), ("uint8_t", "nav_state"),
                                    ("bool", "failsafe")])  # fmt: skip
    w.add_format("vehicle_air_data", [("uint64_t", "timestamp"), ("float", "baro_alt_meter")])
    w.add_format("input_rc", [("uint64_t", "timestamp"), ("uint16_t[18]", "values")])
    w.add_format("vehicle_imu_status", [("uint64_t", "timestamp"), ("float", "accel_vibration_metric"),
                                        ("uint32_t[3]", "accel_clipping")])  # fmt: skip
    w.add_format("vehicle_local_position", [("uint64_t", "timestamp"), ("float", "x"), ("float", "y"), ("float", "z"),
                                            ("float", "vz")])  # fmt: skip

    w.add_format("mission", [("uint64_t", "timestamp"), ("uint16_t", "current_seq"), ("uint16_t", "count"),
                             ("uint8_t", "dataman_id"), ("uint16_t", "mission_update_counter")])  # fmt: skip
    w.add_info("sys_name", "PX4")
    w.add_info("ver_sw", "v1.15.2")
    w.add_info("ver_hw", "CUBEPILOT_CUBEORANGE")
    w.add_info("sys_uuid", "000300000000303339303531")
    w.add_info("time_ref_utc", 0)
    px4_params = {
        "MC_ROLLRATE_P": sim.params.get("ATC_RAT_RLL_P", 0.135) * 1.1,
        "MC_PITCHRATE_P": sim.params.get("ATC_RAT_PIT_P", 0.135) * 1.1,
        "BAT1_N_CELLS": float(cfg.cells),
        "BAT1_CAPACITY": float(sim.params.get("BATT_CAPACITY", cfg.capacity_mah)),
        "BAT1_V_EMPTY": 3.5,
        "PWM_MAIN_MIN1": 1000.0,
        "PWM_MAIN_MAX1": 2000.0,
        "MPC_THR_HOVER": float(sim.params.get("MOT_THST_HOVER", cfg.hover_throttle)),
        "RC_MAP_FLTMODE": 5.0,
        "SYS_AUTOSTART": 4001.0,
        "CA_AIRFRAME": 0.0,
        "MAV_SYS_ID": float(cfg.sysid),
    }
    for k, v in px4_params.items():
        w.add_param(k, v)
    for tc, name, value in sim.param_changes:
        px4_name = {"ATC_RAT_RLL_P": "MC_ROLLRATE_P"}.get(name, name)
        w.add_param(px4_name, value, ts=int(us(tc)))

    i10 = _decimate(sim, 10)
    t10 = us(sim.t[i10])
    n10 = len(i10)
    w.add_data(
        "vehicle_attitude", {"timestamp": t10, "q": _quat(d["roll"][i10], d["pitch"][i10], d["yaw"][i10])}
    )
    w.add_data("vehicle_attitude_setpoint", {
        "timestamp": t10, "q_d": _quat(d["roll_des"][i10], d["pitch_des"][i10], d["yaw_des"][i10]),
        "thrust_body": np.column_stack([np.zeros(n10), np.zeros(n10), -d["thr"][i10]]),
    })  # fmt: skip
    out = np.zeros((n10, 16))
    out[:, :4] = d["pwm"][i10]
    w.add_data("actuator_outputs", {"timestamp": t10, "noutputs": 4, "output": out})
    batch = sim.meta.get("batch")
    if batch is not None:
        # PX4 sensor_accel_fifo (SDLOG_PROFILE "yüksek hızlı IMU"): mesaj başına ≤32 örnek, int16 × scale
        w.add_format("sensor_accel_fifo", [
            ("uint64_t", "timestamp"), ("uint64_t", "timestamp_sample"), ("uint32_t", "device_id"),
            ("float", "dt"), ("float", "scale"), ("uint8_t", "samples"),
            ("int16_t[32]", "x"), ("int16_t[32]", "y"), ("int16_t[32]", "z"),
        ])  # fmt: skip
        rate = float(batch["rate"])
        nb, L, _ = batch["acc"].shape
        scale = 1.0 / 208.0
        k = L // 32
        q = np.clip(np.round(batch["acc"][:, : k * 32] / scale), -32767, 32767).astype(np.int64)
        q = q.reshape(nb * k, 32, 3)
        t_first = (batch["t0"][:, None] + np.arange(k)[None, :] * 32 / rate).reshape(-1)
        w.add_data("sensor_accel_fifo", {
            "timestamp": us(t_first + 32 / rate), "timestamp_sample": us(t_first + 31 / rate),
            "device_id": 1, "dt": 1e6 / rate, "scale": scale, "samples": 32,
            "x": q[..., 0], "y": q[..., 1], "z": q[..., 2],
        })  # fmt: skip
    if cfg.esc_telemetry:
        # PX4 esc_status: iç içe esc_report[8] dizisi; pyulog bunu "esc[k].alan" adlarıyla düzleştirir
        from fla.sim.flight import esc_series

        te, esc = esc_series(sim)
        nm = esc["rpm"].shape[1]
        fields: list[tuple[str, str]] = [("uint64_t", "timestamp"), ("uint8_t", "esc_count")]
        for m in range(nm):
            fields += [("int32_t", f"esc[{m}].esc_rpm"), ("float", f"esc[{m}].esc_voltage"),
                       ("float", f"esc[{m}].esc_current"), ("float", f"esc[{m}].esc_temperature"),
                       ("uint32_t", f"esc[{m}].esc_errorcount")]  # fmt: skip
        w.add_format("esc_status", fields)
        cols: dict[str, Any] = {"timestamp": us(te), "esc_count": nm}
        for m in range(nm):
            cols[f"esc[{m}].esc_rpm"] = np.round(esc["rpm"][:, m]).astype(np.int64)
            cols[f"esc[{m}].esc_voltage"] = esc["volt"][:, m]
            cols[f"esc[{m}].esc_current"] = esc["curr"][:, m]
            cols[f"esc[{m}].esc_temperature"] = esc["temp"][:, m]
            cols[f"esc[{m}].esc_errorcount"] = np.cumsum((esc["err"][:, m] > 5).astype(np.int64)).astype(
                np.int64
            )
        w.add_data("esc_status", cols)
    w.add_data("battery_status", {
        "timestamp": t10, "voltage_v": d["voltage"][i10], "current_a": d["current"][i10],
        "discharged_mah": d["consumed"][i10], "remaining": np.clip(1 - d["consumed"][i10] / cfg.capacity_mah, 0, 1),
        "temperature": 30.0, "cell_count": cfg.cells,
    })  # fmt: skip
    w.add_data("vehicle_magnetometer", {
        "timestamp": t10, "magnetometer_ga": np.column_stack([d["mag_x"][i10], d["mag_y"][i10], d["mag_z"][i10]]) / 1000,
    })  # fmt: skip
    w.add_data("estimator_status", {
        "timestamp": t10, "vel_test_ratio": d["ekf_sv"][i10], "pos_test_ratio": d["ekf_sp"][i10],
        "hgt_test_ratio": d["ekf_sh"][i10], "mag_test_ratio": d["ekf_sm"][i10],
    })  # fmt: skip
    w.add_data("system_power", {"timestamp": t10, "voltage5v_v": d["vcc"][i10]})
    w.add_data("vehicle_air_data", {"timestamp": t10, "baro_alt_meter": cfg.home_alt + d["baro_alt"][i10]})
    rc = np.zeros((n10, 18))
    rc[:, :8] = d["rc"][i10]
    w.add_data("input_rc", {"timestamp": t10, "values": rc})
    w.add_data("vehicle_local_position", {"timestamp": t10, "x": d["north"][i10], "y": d["east"][i10],
                                          "z": -d["up"][i10], "vz": -d["vu"][i10]})  # fmt: skip
    w.add_data("vehicle_imu_status", {
        "timestamp": t10, "accel_vibration_metric": np.sqrt(d["vib_x"][i10] ** 2 + d["vib_y"][i10] ** 2
                                                           + d["vib_z"][i10] ** 2) / 10.0,
        "accel_clipping": np.column_stack([np.zeros(n10), np.zeros(n10), d["clip"][i10]]),
    })  # fmt: skip

    # vehicle_status: arm durumu + nav_state (mod) + failsafe bayrağı
    modes = [e for e in sim.events if e["kind"] == "MODE"]
    w.add_format("vehicle_command", [("uint64_t", "timestamp"), ("float", "param1"), ("float", "param2"),
                                     ("uint32_t", "command"), ("uint8_t", "source_system"),
                                     ("uint16_t", "source_component"), ("bool", "from_external")])  # fmt: skip
    gcs = [e["t"] for e in modes if e["Rsn"] == 2]
    if gcs:  # yer istasyonundan MAV_CMD_DO_SET_MODE
        w.add_data("vehicle_command", {"timestamp": us(np.array(gcs)) - 50_000, "command": 176, "source_system": 255,
                                       "source_component": 190, "from_external": True})  # fmt: skip
    nav = np.full(n10, PX4_NAV["STABILIZE"])
    for e in modes:
        nav[sim.t[i10] >= e["t"]] = PX4_NAV.get(e["mode"], 2)
    fs_flag = np.zeros(n10, dtype=bool)
    for e in modes:
        if e["Rsn"] in (3, 4, 5, 6, 7):
            fs_flag |= (sim.t[i10] >= e["t"]) & (sim.t[i10] < e["t"] + 5)
    arming = np.where(d["armed"][i10] > 0.5, 2, 1)
    w.add_data(
        "vehicle_status", {"timestamp": t10, "arming_state": arming, "nav_state": nav, "failsafe": fs_flag}
    )

    i5 = _decimate(sim, 5)
    t5 = sim.t[i5]
    fix = d["fix"][i5]
    epoch_us = int((pd_epoch(cfg) + 1.0) * 1e6)
    w.add_data("sensor_gps", {
        "timestamp": us(t5), "time_utc_usec": (epoch_us + t5 * 1e6).astype(np.int64),
        "lat": np.where(fix >= 3, np.round(d["lat"][i5] * 1e7), 0), "lon": np.where(fix >= 3, np.round(d["lon"][i5] * 1e7), 0),
        "alt": np.round(d["gps_alt"][i5] * 1000), "eph": d["hdop"][i5] * 1.2, "epv": d["hdop"][i5] * 1.8,
        "hdop": d["hdop"][i5], "vdop": d["hdop"][i5] * 1.3, "vel_m_s": d["gps_speed"][i5],
        "vel_d_m_s": d["gps_vz"][i5], "cog_rad": np.radians(d["gps_course"][i5]), "fix_type": fix,
        "satellites_used": d["nsats"][i5],
    })  # fmt: skip

    w.add_data("sensor_combined", {
        "timestamp": us(sim.imu_t),
        "gyro_rad": np.column_stack([sim.imu["gyr_x"], sim.imu["gyr_y"], sim.imu["gyr_z"]]),
        "accelerometer_m_s2": np.column_stack([sim.imu["acc_x"], sim.imu["acc_y"], sim.imu["acc_z"]]),
    })  # fmt: skip

    # görev: başlangıçta yüklenir; uçuşta değişiklik güncelleme sayacını artırır
    cmd_times = sorted({round(c["t"], 3) for c in sim.commands})
    if cmd_times:
        n_items = max(int(c["CTot"]) for c in sim.commands)
        w.add_data("mission", {
            "timestamp": us(np.array(cmd_times)), "current_seq": 0, "count": n_items, "dataman_id": 0,
            "mission_update_counter": np.arange(1, len(cmd_times) + 1),
        })  # fmt: skip

    # logged messages
    for e in sim.events:
        if e["t"] >= sim.end_time:
            continue
        if e["kind"] == "ERR" and e["Subsys"] == 6:
            w.add_logging(int(us(e["t"])), 4, "Low battery level! Landing")
        elif e["kind"] == "ERR" and e["Subsys"] == 17:
            w.add_logging(int(us(e["t"])), 3, "Failsafe activated: navigation failure, landing")
        elif e["kind"] == "ERR" and e["Subsys"] == 12:
            w.add_logging(int(us(e["t"])), 2, "Free-fall detected! Crash")
        elif e["kind"] == "ERR" and e["Subsys"] == 11 and e["ECode"] == 2:
            w.add_logging(int(us(e["t"])), 4, "GPS glitch detected")
    for tm, text in sim.messages:
        if text.startswith("Arming"):
            w.add_logging(int(us(tm)), 6, "Armed by RC")
    if truncate_bytes is None:
        truncate_bytes = 23 if sim.truncated else 0
    w.write(path, truncate_bytes=truncate_bytes)
    return path


def pd_epoch(cfg: Any) -> float:
    """GPS haftası/ms → Unix saniyesi."""
    from fla.sim.flight import GPS_EPOCH_UNIX, GPS_LEAP_S

    return GPS_EPOCH_UNIX + cfg.gps_week * 604800 + cfg.gps_start_ms / 1000.0 - GPS_LEAP_S
