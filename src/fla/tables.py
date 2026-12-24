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
    16: "INITIALISING", 17: "QSTABILIZE", 18: "QHOVER", 19: "QLOITER", 20: "QLAND", 21: "QRTL", 22: "QAUTOTUNE",
    23: "QACRO", 24: "THERMAL", 25: "LOITER_ALT_QLAND", 26: "AUTOLAND",
}  # fmt: skip
ROVER_MODES = {
    0: "MANUAL", 1: "ACRO", 3: "STEERING", 4: "HOLD", 5: "LOITER", 6: "FOLLOW", 7: "SIMPLE", 8: "DOCK",
    9: "CIRCLE", 10: "AUTO", 11: "RTL", 12: "SMART_RTL", 15: "GUIDED", 16: "INITIALISING",
}  # fmt: skip
SUB_MODES = {
    0: "STABILIZE", 1: "ACRO", 2: "ALT_HOLD", 3: "AUTO", 4: "GUIDED", 7: "CIRCLE", 9: "SURFACE", 16: "POSHOLD",
    19: "MANUAL", 20: "MOTOR_DETECT", 21: "SURFTRAK",
}  # fmt: skip
BLIMP_MODES = {0: "LAND", 1: "MANUAL", 2: "VELOCITY", 3: "LOITER", 4: "RTL"}

MODES_BY_VEHICLE = {
    "copter": COPTER_MODES,
    "plane": PLANE_MODES,
    "rover": ROVER_MODES,
    "sub": SUB_MODES,
    "blimp": BLIMP_MODES,
}

# PX4 MAV_TYPE (MAVLink MAV_TYPE_*) → motor sayısı
MOTORS_BY_MAV_TYPE = {2: 4, 13: 6, 14: 8, 15: 3, 29: 12, 35: 10}

# Otomatik / güvenli dönüş modları (güvenlik analizinde kullanılır)
RETURN_MODES = {"RTL", "LAND", "SMART_RTL", "AUTO_RTL", "QRTL", "QLAND", "AUTOLAND", "BRAKE", "SURFACE"}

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
    36: ("SOARING_ALT_TOO_HIGH", "süzülme: irtifa çok yüksek"),
    37: ("SOARING_ALT_TOO_LOW", "süzülme: irtifa çok düşük"),
    38: ("SOARING_DRIFT_EXCEEDED", "süzülme: sürüklenme sınırı aşıldı"),
    39: ("RTL_COMPLETE_SWITCHING_TO_VTOL_LAND_RTL", "RTL bitti, dikey inişe geçiş"),
    40: ("RTL_COMPLETE_SWITCHING_TO_FIXEDWING_AUTOLAND", "RTL bitti, otomatik inişe geçiş"),
    41: ("MISSION_CMD", "görev komutu"),
    42: ("FRSKY_COMMAND", "FrSky komutu"),
    43: ("FENCE_RETURN_PREVIOUS_MODE", "sanal çitten dönüş, önceki mod"),
    44: ("QRTL_INSTEAD_OF_RTL", "RTL yerine QRTL"),
    45: ("AUTO_RTL_EXIT", "otomatik RTL'den çıkış"),
    46: ("LOITER_ALT_REACHED_QLAND", "bekleme irtifasına ulaşıldı, QLAND"),
    47: ("LOITER_ALT_IN_VTOL", "VTOL durumunda bekleme irtifası"),
    48: ("RADIO_FAILSAFE_RECOVERY", "kumanda failsafe'ten dönüş"),
    49: ("QLAND_INSTEAD_OF_RTL", "RTL yerine QLAND"),
    50: ("DEADRECKON_FAILSAFE", "ölü hesap (dead reckoning) failsafe"),
    51: ("MODE_TAKEOFF_FAILSAFE", "kalkış modunda failsafe"),
    52: ("DDS_COMMAND", "DDS/ROS2 komutu"),
    53: ("AUX_FUNCTION", "yardımcı anahtar (RCx_OPTION)"),
    54: ("FIXED_WING_AUTOLAND", "sabit kanat otomatik iniş"),
    55: ("FENCE_REENABLE", "sanal çit yeniden etkin"),
}

FAILSAFE_REASONS = {3, 4, 5, 6, 7, 10, 11, 19, 25, 28, 29, 50, 51}
# Otopilotun kendi kararıyla yaptığı geçişler: pilot, GCS veya betik komutu yoktur
AUTO_REASONS = {8, 9, *range(12, 17), *range(20, 25), 26, 27, 31, *range(33, 42), *range(43, 50), 54, 55}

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


# (alt sistem, kod) → alt sisteme özgü metin; diğer kodlar genel anlamlarıyla yazılır
_ERR_TEXTS: dict[tuple[str, int], str] = {
    ("RADIO", 2): "Kumanda: geç gelen çerçeve",
    ("GPS", 0): "GPS sıçraması düzeldi",
    ("GPS", 2): "GPS sıçraması (glitch) algılandı",
    ("CRASH_CHECK", 1): "Çarpma algılandı (crash) — motorlar durduruldu",
    ("CRASH_CHECK", 2): "Kontrol kaybı algılandı",
    ("FLIP", 2): "Takla (flip) iptal edildi",
    ("PARACHUTES", 2): "Paraşüt açılmadı: irtifa çok düşük",
    ("PARACHUTES", 3): "Paraşüt açılmadı: araç yerde",
    ("EKFCHECK", 0): "EKF varyansı düzeldi",
    ("EKFCHECK", 2): "EKF varyansı yüksek (kötü kestirim)",
    ("BARO", 2): "Barometre sıçraması (glitch) algılandı",
    ("BARO", 3): "Derinlik ölçümü hatalı",
    ("TERRAIN", 2): "Arazi verisi eksik",
    ("NAVIGATION", 2): "Hedef nokta ayarlanamadı",
    ("NAVIGATION", 3): "RTL yeniden başlatıldı",
    ("NAVIGATION", 4): "Daire (circle) başlatılamadı",
    ("NAVIGATION", 5): "Hedef nokta sanal çitin dışında",
    ("NAVIGATION", 6): "RTL: arazi takibi için mesafe sensörü yok",
}


def err_code_text(subsys: int, code: int, vehicle: str = "copter") -> str:
    """ERR mesajını insan okunur Türkçe metne çevirir."""
    name, desc, is_fs = ERR_SUBSYSTEMS.get(subsys, (f"SUBSYS_{subsys}", f"alt sistem {subsys}", False))
    if is_fs:
        return f"{desc}: {'düzeldi' if code == 0 else 'TETİKLENDİ'}"
    if (name, code) in _ERR_TEXTS:
        return _ERR_TEXTS[name, code]
    if name == "EKF_PRIMARY":
        return f"EKF birincil çekirdek {code} numaralıya geçti (lane switch)"
    if name == "FLIGHT_MODE":
        mode = MODES_BY_VEHICLE.get(vehicle, COPTER_MODES).get(code, str(code))
        return f"{mode} moduna geçilemedi"
    if name == "THRUST_LOSS_CHECK":
        return "İtki kaybı algılandı (motor/pervane/batarya yetersiz)" if code else "İtki kaybı düzeldi"
    if name == "CPU":
        return "İşlemci aşırı yük / zamanlama hatası"
    generic = {0: "düzeldi", 1: "başlatılamadı", 4: "sağlıksız"}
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
    26: ("SET_SIMPLE_ON", "basit (simple) mod açık"),
    27: ("SET_SIMPLE_OFF", "basit (simple) mod kapalı"),
    28: ("NOT_LANDED", "kalkış (yerde değil)"),
    29: ("SET_SUPERSIMPLE_ON", "süper basit mod açık"),
    30: ("AUTOTUNE_INITIALISED", "AutoTune başladı"),
    31: ("AUTOTUNE_OFF", "AutoTune kapandı"),
    32: ("AUTOTUNE_RESTART", "AutoTune yeniden başladı"),
    33: ("AUTOTUNE_SUCCESS", "AutoTune başarılı"),
    34: ("AUTOTUNE_FAILED", "AutoTune başarısız"),
    35: ("AUTOTUNE_REACHED_LIMIT", "AutoTune kazanç sınırına ulaştı"),
    36: ("AUTOTUNE_PILOT_TESTING", "pilot AutoTune kazançlarını deniyor"),
    37: ("AUTOTUNE_SAVEDGAINS", "AutoTune kazançları kaydedildi"),
    38: ("SAVE_TRIM", "trim kaydedildi"),
    39: ("SAVEWP_ADD_WP", "bulunulan konum göreve eklendi"),
    41: ("FENCE_ENABLE", "sanal çit açıldı"),
    42: ("FENCE_DISABLE", "sanal çit kapatıldı"),
    43: ("ACRO_TRAINER_OFF", "acro eğitmeni kapalı"),
    44: ("ACRO_TRAINER_LEVELING", "acro eğitmeni: düzeltme"),
    45: ("ACRO_TRAINER_LIMITED", "acro eğitmeni: sınırlı"),
    46: ("GRIPPER_GRAB", "tutucu kapandı"),
    47: ("GRIPPER_RELEASE", "tutucu açıldı"),
    49: ("PARACHUTE_DISABLED", "paraşüt devre dışı"),
    50: ("PARACHUTE_ENABLED", "paraşüt etkin"),
    51: ("PARACHUTE_RELEASED", "PARAŞÜT AÇILDI"),
    52: ("LANDING_GEAR_DEPLOYED", "iniş takımı açıldı"),
    53: ("LANDING_GEAR_RETRACTED", "iniş takımı toplandı"),
    54: ("MOTORS_EMERGENCY_STOPPED", "motor acil durdurma"),
    55: ("MOTORS_EMERGENCY_STOP_CLEARED", "motor acil durdurma kaldırıldı"),
    56: ("MOTORS_INTERLOCK_DISABLED", "motor kilidi kapalı"),
    57: ("MOTORS_INTERLOCK_ENABLED", "motor kilidi açık"),
    58: ("ROTOR_RUNUP_COMPLETE", "rotor çalışma devrine ulaştı"),
    59: ("ROTOR_SPEED_BELOW_CRITICAL", "rotor devri kritik sınırın altında"),
    60: ("EKF_ALT_RESET", "EKF irtifa sıfırlama"),
    61: ("LAND_CANCELLED_BY_PILOT", "iniş pilot tarafından iptal edildi"),
    62: ("EKF_YAW_RESET", "EKF yön (yaw) sıfırlama"),
    63: ("AVOIDANCE_ADSB_ENABLE", "ADS-B kaçınma açık"),
    64: ("AVOIDANCE_ADSB_DISABLE", "ADS-B kaçınma kapalı"),
    65: ("AVOIDANCE_PROXIMITY_ENABLE", "engelden kaçınma açık"),
    66: ("AVOIDANCE_PROXIMITY_DISABLE", "engelden kaçınma kapalı"),
    67: ("GPS_PRIMARY_CHANGED", "birincil GPS değişti"),
    71: ("ZIGZAG_STORE_A", "ZigZag A noktası kaydedildi"),
    72: ("ZIGZAG_STORE_B", "ZigZag B noktası kaydedildi"),
    73: ("LAND_REPO_ACTIVE", "pilot inişte konum düzeltiyor"),
    74: ("STANDBY_ENABLE", "bekleme modu açık"),
    75: ("STANDBY_DISABLE", "bekleme modu kapalı"),
    76: ("FENCE_ALT_MAX_ENABLE", "azami irtifa çiti açıldı"),
    77: ("FENCE_ALT_MAX_DISABLE", "azami irtifa çiti kapatıldı"),
    78: ("FENCE_CIRCLE_ENABLE", "dairesel çit açıldı"),
    79: ("FENCE_CIRCLE_DISABLE", "dairesel çit kapatıldı"),
    80: ("FENCE_ALT_MIN_ENABLE", "asgari irtifa çiti açıldı"),
    81: ("FENCE_ALT_MIN_DISABLE", "asgari irtifa çiti kapatıldı"),
    82: ("FENCE_POLYGON_ENABLE", "çokgen çit açıldı"),
    83: ("FENCE_POLYGON_DISABLE", "çokgen çit kapatıldı"),
    85: ("EK3_SOURCES_SET_TO_PRIMARY", "EKF3 birincil kaynak kümesine geçti"),
    86: ("EK3_SOURCES_SET_TO_SECONDARY", "EKF3 ikincil kaynak kümesine geçti"),
    87: ("EK3_SOURCES_SET_TO_TERTIARY", "EKF3 üçüncül kaynak kümesine geçti"),
    90: ("AIRSPEED_PRIMARY_CHANGED", "birincil hava hızı sensörü değişti"),
    163: ("SURFACED", "yüzeye çıktı"),
    164: ("NOT_SURFACED", "yüzeyden ayrıldı"),
    165: ("BOTTOMED", "dibe değdi"),
    166: ("NOT_BOTTOMED", "dipten ayrıldı"),
}

# FRAME_CLASS → motorların bağlı olduğu çıkışlar (SERVOn_FUNCTION bilgisi olmayan loglar için)
FRAME_CLASS_MOTORS: dict[int, tuple[int, ...]] = {
    1: tuple(range(1, 5)),  # quad
    2: tuple(range(1, 7)),  # hexa
    3: tuple(range(1, 9)),  # octa
    4: tuple(range(1, 9)),  # octaquad
    5: tuple(range(1, 7)),  # Y6
    7: (1, 2, 4),  # tri (yaw servosu 7. çıkışta)
    12: tuple(range(1, 13)),  # dodecahexa
    14: tuple(range(1, 11)),  # deca
}

# PX4 nav_state → mod adı
PX4_NAV_STATES = {
    0: "MANUAL", 1: "ALTCTL", 2: "POSCTL", 3: "AUTO_MISSION", 4: "AUTO_LOITER", 5: "AUTO_RTL",
    6: "POSITION_SLOW", 7: "GUIDED_COURSE", 8: "ALTITUDE_CRUISE", 9: "MANUAL_PARKING", 10: "ACRO", 11: "FREE2",
    12: "DESCEND",
    13: "TERMINATION", 14: "OFFBOARD", 15: "STAB", 16: "FREE1", 17: "AUTO_TAKEOFF", 18: "AUTO_LAND",
    19: "AUTO_FOLLOW_TARGET", 20: "AUTO_PRECLAND", 21: "ORBIT", 22: "AUTO_VTOL_TAKEOFF",
    **{23 + k: f"EXTERNAL{k + 1}" for k in range(8)},
}  # fmt: skip
PX4_RETURN_STATES = {"AUTO_RTL", "AUTO_LAND", "DESCEND", "TERMINATION", "AUTO_PRECLAND"}
