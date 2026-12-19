"""ArduPilot / PX4 kod tabloları ve Türkçe karşılıkları."""

from __future__ import annotations

COPTER_MODES = {
    0: "STABILIZE", 1: "ACRO", 2: "ALT_HOLD", 3: "AUTO", 4: "GUIDED", 5: "LOITER", 6: "RTL", 7: "CIRCLE",
    9: "LAND", 11: "DRIFT", 13: "SPORT", 14: "FLIP", 15: "AUTOTUNE", 16: "POSHOLD", 17: "BRAKE",
    18: "THROW", 19: "AVOID_ADSB", 20: "GUIDED_NOGPS", 21: "SMART_RTL", 22: "FLOWHOLD", 23: "FOLLOW",
    24: "ZIGZAG", 25: "SYSTEMID", 26: "AUTOROTATE", 27: "AUTO_RTL", 28: "TURTLE",
}  # fmt: skip
PLANE_MODES = {
    0: "MANUAL", 1: "CIRCLE", 2: "STABILIZE", 3: "TRAINING", 4: "ACRO", 5: "FBWA", 6: "FBWB", 7: "CRUISE",
    8: "AUTOTUNE", 10: "AUTO", 11: "RTL", 12: "LOITER", 13: "TAKEOFF", 14: "AVOID_ADSB", 15: "GUIDED",
    17: "QSTABILIZE", 18: "QHOVER", 19: "QLOITER", 20: "QLAND", 21: "QRTL", 22: "QAUTOTUNE", 23: "QACRO",
    24: "THERMAL", 25: "LOITER_ALT_QLAND",
}  # fmt: skip
ROVER_MODES = {
    0: "MANUAL", 1: "ACRO", 3: "STEERING", 4: "HOLD", 5: "LOITER", 6: "FOLLOW", 7: "SIMPLE", 8: "DOCK",
    9: "CIRCLE", 10: "AUTO", 11: "RTL", 12: "SMART_RTL", 15: "GUIDED",
}  # fmt: skip

MODES_BY_VEHICLE = {"copter": COPTER_MODES, "plane": PLANE_MODES, "rover": ROVER_MODES}

# Otomatik / güvenli dönüş modları (güvenlik analizinde kullanılır)
RETURN_MODES = {"RTL", "LAND", "SMART_RTL", "AUTO_RTL", "QRTL", "QLAND", "BRAKE"}

# MODE.Rsn (ModeReason) → (kod adı, Türkçe açıklama)
MODE_REASONS: dict[int, tuple[str, str]] = {
    0: ("UNKNOWN", "bilinmiyor"),
    1: ("RC_COMMAND", "kumanda (RC) anahtarı"),
    2: ("GCS_COMMAND", "yer kontrol istasyonu (GCS) komutu"),
    3: ("RADIO_FAILSAFE", "kumanda sinyali kaybı failsafe"),
    4: ("BATTERY_FAILSAFE", "batarya failsafe"),
    5: ("GCS_FAILSAFE", "GCS bağlantı kaybı failsafe"),
    6: ("EKF_FAILSAFE", "EKF (konum kestirimi) failsafe"),
    7: ("GPS_GLITCH", "GPS sıçraması"),
    8: ("MISSION_END", "görev sonu"),
    9: ("THROTTLE_LAND_ESCAPE", "iniş iptali (gaz)"),
    10: ("FENCE_BREACHED", "sanal çit (geofence) ihlali"),
    11: ("TERRAIN_FAILSAFE", "arazi verisi failsafe"),
    12: ("BRAKE_TIMEOUT", "fren zaman aşımı"),
    13: ("FLIP_COMPLETE", "takla tamamlandı"),
    14: ("AVOIDANCE", "çarpışma önleme"),
    15: ("AVOIDANCE_RECOVERY", "çarpışma önleme sonrası dönüş"),
    16: ("THROW_COMPLETE", "atarak kalkış tamamlandı"),
    17: ("TERMINATE", "uçuş sonlandırma"),
    18: ("TOY_MODE", "oyuncak modu"),
    19: ("CRASH_FAILSAFE", "çarpma failsafe"),
    20: ("SOARING_FBW_B_WITH_MOTOR_RUNNING", "süzülme"),
    21: ("SOARING_THERMAL_DETECTED", "termal algılandı"),
    22: ("SOARING_THERMAL_ESTIMATE_DETERIORATED", "termal kestirimi bozuldu"),
    23: ("VTOL_FAILED_TRANSITION", "VTOL geçişi başarısız"),
    24: ("VTOL_FAILED_TAKEOFF", "VTOL kalkışı başarısız"),
    25: ("FAILSAFE", "genel failsafe"),
    26: ("INITIALISED", "açılış"),
    27: ("SURFACE_COMPLETE", "yüzeye çıkış tamamlandı"),
    28: ("BAD_DEPTH", "derinlik hatası"),
    29: ("LEAK_FAILSAFE", "sızıntı failsafe"),
    30: ("SERVOTEST", "servo testi"),
    31: ("STARTUP", "başlangıç"),
    32: ("SCRIPTING", "Lua betiği"),
    33: ("UNAVAILABLE", "mod kullanılamaz"),
    34: ("AUTOROTATION_START", "otorotasyon başladı"),
    35: ("AUTOROTATION_BAILOUT", "otorotasyon iptal"),
    41: ("MISSION_CMD", "görev komutu"),
    42: ("FRSKY_COMMAND", "FrSky komutu"),
    48: ("RADIO_FAILSAFE_RECOVERY", "kumanda failsafe'ten dönüş"),
    50: ("DEADRECKON_FAILSAFE", "ölü hesap (dead reckoning) failsafe"),
    52: ("DDS_COMMAND", "DDS/ROS2 komutu"),
}

FAILSAFE_REASONS = {3, 4, 5, 6, 7, 10, 11, 19, 25, 29, 50}

# ERR.Subsys → (ad, Türkçe açıklama, failsafe mi)
ERR_SUBSYSTEMS: dict[int, tuple[str, str, bool]] = {
    1: ("MAIN", "ana sistem", False),
    2: ("RADIO", "kumanda alıcısı", False),
    3: ("COMPASS", "pusula", False),
    4: ("OPTFLOW", "optik akış", False),
    5: ("FAILSAFE_RADIO", "kumanda sinyali failsafe", True),
    6: ("FAILSAFE_BATT", "batarya failsafe", True),
    7: ("FAILSAFE_GPS", "GPS failsafe", True),
    8: ("FAILSAFE_GCS", "GCS bağlantı failsafe", True),
    9: ("FAILSAFE_FENCE", "sanal çit failsafe", True),
    10: ("FLIGHT_MODE", "uçuş modu değiştirilemedi", False),
    11: ("GPS", "GPS", False),
    12: ("CRASH_CHECK", "çarpma kontrolü", False),
    13: ("FLIP", "takla", False),
    14: ("AUTOTUNE", "AutoTune", False),
    15: ("PARACHUTES", "paraşüt", False),
    16: ("EKFCHECK", "EKF kontrolü", False),
    17: ("FAILSAFE_EKFINAV", "EKF/INAV failsafe", True),
    18: ("BARO", "barometre", False),
    19: ("CPU", "işlemci", False),
    20: ("FAILSAFE_ADSB", "ADS-B failsafe", True),
    21: ("TERRAIN", "arazi verisi", False),
    22: ("NAVIGATION", "navigasyon", False),
    23: ("FAILSAFE_TERRAIN", "arazi failsafe", True),
    24: ("EKF_PRIMARY", "EKF birincil çekirdek değişimi (lane switch)", False),
    25: ("THRUST_LOSS_CHECK", "itki kaybı kontrolü", False),
    26: ("FAILSAFE_SENSORS", "sensör failsafe", True),
    27: ("FAILSAFE_LEAK", "sızıntı failsafe", True),
    28: ("PILOT_INPUT", "pilot girişi", False),
    29: ("FAILSAFE_VIBE", "titreşim failsafe", True),
    30: ("INTERNAL_ERROR", "dahili hata", False),
    31: ("FAILSAFE_DEADRECKON", "ölü hesap failsafe", True),
}


def err_code_text(subsys: int, code: int) -> str:
    """ERR mesajını insan okunur Türkçe metne çevirir."""
    name, desc, is_fs = ERR_SUBSYSTEMS.get(subsys, (f"SUBSYS_{subsys}", f"alt sistem {subsys}", False))
    if is_fs:
        return f"{desc}: {'düzeldi' if code == 0 else 'TETİKLENDİ'}"
    if name == "CRASH_CHECK":
        return {1: "Çarpma algılandı (crash) — motorlar durduruldu", 2: "Kontrol kaybı algılandı"}.get(
            code, f"çarpma kontrolü kodu {code}"
        )
    if name == "GPS":
        return {0: "GPS sıçraması düzeldi", 2: "GPS sıçraması (glitch) algılandı"}.get(
            code, f"GPS hata kodu {code}"
        )
    if name == "EKFCHECK":
        return {0: "EKF varyansı düzeldi", 2: "EKF varyansı yüksek (kötü kestirim)"}.get(
            code, f"EKF kontrol kodu {code}"
        )
    if name == "EKF_PRIMARY":
        return f"EKF birincil çekirdek {code} numaralıya geçti (lane switch)"
    if name == "FLIGHT_MODE":
        mode = COPTER_MODES.get(code, str(code))
        return f"{mode} moduna geçilemedi"
    if name == "THRUST_LOSS_CHECK":
        return "İtki kaybı algılandı (motor/pervane/batarya yetersiz)" if code else "İtki kaybı düzeldi"
    if name == "RADIO" and code == 2:
        return "Kumanda: geç gelen çerçeve"
    if name == "CPU":
        return "İşlemci aşırı yük / zamanlama hatası"
    generic = {0: "düzeldi", 1: "başlatılamadı", 2: "sağlıksız", 3: "sağlıksız (2)", 4: "sağlıksız (3)"}
    return f"{desc}: {generic.get(code, f'kod {code}')}"


# EV.Id → (ad, Türkçe)
EVENTS: dict[int, tuple[str, str]] = {
    7: ("AP_STATE", "otopilot durum değişimi"),
    10: ("ARMED", "motorlar arm edildi"),
    11: ("DISARMED", "motorlar disarm edildi"),
    15: ("AUTO_ARMED", "otomatik arm"),
    17: ("LAND_COMPLETE_MAYBE", "iniş tamamlanmış olabilir"),
    18: ("LAND_COMPLETE", "iniş tamamlandı"),
    19: ("LOST_GPS", "GPS kaybedildi"),
    21: ("FLIP_START", "takla başladı"),
    22: ("FLIP_END", "takla bitti"),
    25: ("SET_HOME", "ev konumu ayarlandı"),
    28: ("NOT_LANDED", "kalkış (yerde değil)"),
    30: ("AUTOTUNE_INITIALISED", "AutoTune başladı"),
    31: ("AUTOTUNE_OFF", "AutoTune kapandı"),
    33: ("AUTOTUNE_SUCCESS", "AutoTune başarılı"),
    34: ("AUTOTUNE_FAILED", "AutoTune başarısız"),
    37: ("AUTOTUNE_SAVEDGAINS", "AutoTune kazançları kaydedildi"),
    38: ("SAVE_TRIM", "trim kaydedildi"),
    41: ("FENCE_ENABLE", "sanal çit açıldı"),
    42: ("FENCE_DISABLE", "sanal çit kapatıldı"),
    49: ("PARACHUTE_DISABLED", "paraşüt devre dışı"),
    50: ("PARACHUTE_ENABLED", "paraşüt etkin"),
    51: ("PARACHUTE_RELEASED", "PARAŞÜT AÇILDI"),
    54: ("MOTORS_EMERGENCY_STOPPED", "motor acil durdurma"),
    55: ("MOTORS_EMERGENCY_STOP_CLEARED", "motor acil durdurma kaldırıldı"),
    56: ("MOTORS_INTERLOCK_DISABLED", "motor kilidi kapalı"),
    57: ("MOTORS_INTERLOCK_ENABLED", "motor kilidi açık"),
    60: ("EKF_ALT_RESET", "EKF irtifa sıfırlama"),
    61: ("LAND_CANCELLED_BY_PILOT", "iniş pilot tarafından iptal edildi"),
    62: ("EKF_YAW_RESET", "EKF yön (yaw) sıfırlama"),
    67: ("GPS_PRIMARY_CHANGED", "birincil GPS değişti"),
    163: ("STANDBY_ENABLE", "bekleme modu açık"),
    164: ("STANDBY_DISABLE", "bekleme modu kapalı"),
}

# Hareket eden çerçeve sınıfı → motor sayısı (FRAME_CLASS)
FRAME_CLASS_MOTORS = {1: 4, 2: 6, 3: 8, 4: 8, 5: 6, 7: 3, 10: 1, 12: 12, 13: 6, 14: 10, 15: 4}

# PX4 nav_state → mod adı
PX4_NAV_STATES = {
    0: "MANUAL", 1: "ALTCTL", 2: "POSCTL", 3: "AUTO_MISSION", 4: "AUTO_LOITER", 5: "AUTO_RTL",
    6: "POSITION_SLOW", 7: "FREE5", 8: "FREE4", 9: "FREE3", 10: "ACRO", 11: "FREE2", 12: "DESCEND",
    13: "TERMINATION", 14: "OFFBOARD", 15: "STAB", 16: "FREE1", 17: "AUTO_TAKEOFF", 18: "AUTO_LAND",
    19: "AUTO_FOLLOW_TARGET", 20: "AUTO_PRECLAND", 21: "ORBIT", 22: "AUTO_VTOL_TAKEOFF",
}  # fmt: skip
PX4_RETURN_STATES = {"AUTO_RTL", "AUTO_LAND", "DESCEND", "TERMINATION", "AUTO_PRECLAND"}
