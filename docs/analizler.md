# Analizler

Bu belge her kontrolün **ne yaptığını**, **hangi veriyi kullandığını**, **eşiğini** ve **neden önemli olduğunu** anlatır. Eşikler `thresholds.yaml` içindedir (`fla config init` ile kopyalayıp değiştirebilirsiniz). Parantez içindeki anahtarlar o dosyadaki adlardır.

Seviyeler:

* **Kritik**: uçuş güvenliğini doğrudan tehdit eder. Skordan −20.
* **Uyarı**: düzeltilmesi gereken sorun. Skordan −7.
* **Bilgi**: bilgilendirme, skoru etkilemez.

Çoğu kontrol yalnızca **havada geçen süreye** bakar (arm'lı ve kalkışa göre `flight.airborne_alt_m` = 1 m üstü). Böylece yerdeki gürültü yanlış alarm üretmez. Gereken veri logda yoksa modül atlanır ve raporun "Atlanan modüller" kısmında nedeni yazılır.

**Araç tipi:** motor dengesi/hover kontrolleri yalnızca multikopterde çalışır. Tutum kontrolü rover'da çalışmaz. Uçakta yatış sınırı `LIM_ROLL_CD` parametresinden alınır (en az 90°). Varsayılan ML modeli yalnızca multikopter uçuşlarıyla eğitildiği için uçak ve rover loglarında atlanır; bu araçlar için `fla ml train` ile kendi modelinizi eğitin.

---

## Titreşim (`vibration`)

**Veri:** ArduPilot `VIBE` (VibeX/Y/Z, Clip0-2). PX4'te ham ivmeölçerden (`sensor_combined`) 5 Hz yüksek geçiren filtre ve kayan RMS ile eşdeğer metrik hesaplanır. FFT için `IMU` (ham ivme) veya ArduPilot toplu örnekleme (`ISBH/ISBD`) kullanılır.

| Kod | Seviye | Kural |
|---|---|---|
| `VIB_HIGH_X/Y/Z` | Uyarı / Kritik | Eksen titreşimi uçuşun en az %5'inde (`sustained_fraction`) 30 m/s² (`warn`) / 60 m/s² (`critical`) üstünde. PX4'te 10 / 20 m/s² (`px4_warn`, `px4_critical`): metrik filtrelenmiş `sensor_combined`'dan türetildiği için daha düşük ölçeklidir; değerler Flight Review'daki etiketli uçuşlardan seçildi |
| `VIB_CLIPPING` | Uyarı / Kritik | Clip sayacı uçuşta arttı: ivmeölçer ±16 g sınırına ulaştı, ivme verisi kesildi |
| `VIB_Z_DOMINANT` | Bilgi | Z ortalaması X/Y'nin 1.6 katı (`z_dominance_ratio`) ve ≥15 m/s²: pervane dengesizliği veya sert montaj belirtisi |
| `VIB_FFT_PEAK` | Bilgi / Uyarı | 20 Hz üstünde (`fft_min_freq_hz`) medyanın 6 katından (`fft_min_peak_ratio`) güçlü tepe. Harmonik notch parametre önerisi (`INS_HNTCH_*`) verilir. ESC RPM telemetrisi varsa tepenin motor dönüşünün kaçıncı harmoniği olduğu bulunur: örtüşürse RPM tabanlı notch (`INS_HNTCH_MODE=3`, PX4: `IMU_GYRO_DNF_EN`), örtüşmezse gövde rezonansı ve sabit notch önerilir |

**Neden önemli:** Yüksek titreşim EKF'in ivmeölçere güvenini bozar. Araç irtifa tutamaz, aşırı durumda tırmanarak kontrolden çıkabilir.

## Batarya (`battery`)

**Veri:** `BAT` / `CURR` (ArduPilot), `battery_status` (PX4). Hücre sayısı `BATT_CELLS`/`BAT1_N_CELLS` parametresinden veya başlangıç voltajından (4.2 V/hücre) tahmin edilir.

| Kod | Seviye | Kural |
|---|---|---|
| `BAT_LOW_CELL` | Uyarı / Kritik | Yük altında hücre başı voltaj 2 sn boyunca (`low_cell_window_s`) < 3.5 V (`cell_warn_v`) / < 3.3 V (`cell_critical_v`). Kısa çökmeler `BAT_SAG` olarak raporlanır. Li-ion için `--profile liion` |
| `BAT_SAG` | Uyarı | 1 sn içinde akım ≥5 A artarken hücre başı ≥0.25 V düşüş: iç direnç yüksek (yaşlı/soğuk batarya). Hücre başı iç direnç tahmini verilir |
| `BAT_NO_CURRENT` | Bilgi | Akım sürekli ~0: akım sensörü yapılandırılmamış, mAh ve kalan süre ölçülemez |
| `BAT_CONSUMPTION` | Bilgi | Ortalama akım, mAh/dk ve kapasitenin %80'ine göre tahmini uçuş süresi |
| `BAT_HOT` | Uyarı | Batarya sıcaklığı > 60 °C (`temp_warn_c`) |

## Motorlar (`motors`)

**Veri:** `RCOU` (motor kanalları `SERVOn_FUNCTION` → `FRAME_CLASS` → sezgisel sırasıyla belirlenir), PX4 `actuator_outputs`. Değerlendirme **hover** anlarında yapılır (|dikey hız| < 0.5 m/s, ≥3 sn).

| Kod | Seviye | Kural |
|---|---|---|
| `MOT_IMBALANCE` | Uyarı / Kritik | Bir motor hover'da ortalamadan %10 (`hover_imbalance_warn`) / %20 fazla çalışıyor: o motor/ESC/pervane zayıf |
| `MOT_COG_OFFSET` | Uyarı | Bir taraftaki motorlar birlikte yüksek: ağırlık merkezi o tarafa kaymış (quad X/+ yerleşimi) |
| `MOT_YAW_IMBALANCE` | Uyarı | CW ve CCW motor grupları arasında %15 (`yaw_group_imbalance_warn`) fark: eğik motor veya yanlış pervane. Sağlıklı gerçek uçuşlarda bu fark medyan %8'dir |
| `MOT_SATURATION` | Uyarı / Kritik | Uçuşun %2'sinden fazlasında bir motor maks PWM'e 50 µs'den yakın: kontrol payı kalmamış |
| `MOT_HOVER_THROTTLE_HIGH` | Uyarı | Hover gazı > 0.6 (`hover_throttle_warn`): araç ağır veya güçsüz (itki/ağırlık < 2) |

## ESC telemetrisi (`esc`)

**Veri:** ArduPilot `ESC` mesajı veya PX4 `esc_status` konusu (DShot/BLHeli_32/AM32/KISS telemetrisi: RPM, voltaj, akım, sıcaklık, hata oranı). ESC telemetrisi yoksa modül atlanır.

| Kod | Seviye | Kural |
|---|---|---|
| `ESC_TEMP_HIGH` | Uyarı / Kritik | ESC sıcaklığı ≥2 sn boyunca 85 °C (`temp_warn_c`) / 105 °C (`temp_critical_c`) üstünde. Tek ESC diğerlerinden 20 °C'den fazla sıcaksa sorun o motora özgü kabul edilir |
| `ESC_RPM_IMBALANCE` | Uyarı / Kritik | Hover'da bir motorun ortalama RPM'i medyandan %8 / %15 sapıyor: hasarlı/yanlış pervane veya zorlanan motor |
| `ESC_RPM_DROPOUT` | Kritik | Havadayken diğer motorlar dönerken bir ESC ≥0.3 sn 0 RPM bildiriyor: desync, motor durması veya telemetri kesintisi |
| `ESC_TELEM_ERRORS` | Uyarı | Uçuş boyunca medyan telemetri hata oranı > %10 |

## GPS (`gps`)

| Kod | Seviye | Kural |
|---|---|---|
| `GPS_FIX_LOST` | Kritik | Havadayken 3D fix kaybı (≥2 sn, `min_bad_duration_s`) |
| `GPS_LOW_SATS` | Uyarı | Uydu sayısı < 6 (`min_sats_warn`) |
| `GPS_HIGH_HDOP` | Uyarı | HDOP > 2.0 (`hdop_warn`) |
| `GPS_JUMP` | Uyarı | Ardışık noktalar arası hız > 50 m/s (`max_speed_mps`): glitch |

Haritada sorunlu bölümler kırmızı çizilir.

## Pusula (`compass`)

| Kod | Seviye | Kural |
|---|---|---|
| `MAG_CURRENT_CORRELATION` | Uyarı / Kritik | Manyetik alan şiddeti \|B\| akımla (yoksa gazla) birlikte değişiyor. Yönün etkisi (cos/sin yaw harmonikleri) kısmi korelasyonla çıkarılır. r ≥ 0.5 / 0.75 ve etki ≥ %3 |
| `MAG_FIELD_VARIATION` | Uyarı / Kritik | \|B\| uçuş içinde %25 / %45'ten fazla değişiyor |
| `MAG_INCONSISTENT` | Uyarı | İki pusula arasında 15°'den fazla yön farkı |
| `MAG_HEADING_TRACK_DIFF` | Bilgi | Hızlı düz uçuşta burun yönü ile GPS rotası arasında 30°'den büyük sürekli fark |

## Tutum / PID (`attitude`)

| Kod | Seviye | Kural |
|---|---|---|
| `ATT_OSCILLATION` | Uyarı / Kritik | 2–15 Hz aralığında jiroskop/takip hatası spektrumunda medyanın 8 katı tepe ve ≥1° genlik: PID kazançları (P/D) fazla yüksek |
| `ATT_TRACKING_ERROR` | Uyarı / Kritik | Roll/pitch istenen-gerçek farkı RMS > 4° / 6° veya %99'luk > 15°: kazançlar düşük, rüzgâr veya motor doyumu. Aracın hedefi doğal tepki gecikmesiyle (en çok 0.25 sn) izlemesi hata sayılmaz |
| `ATT_YAW_TRACKING` | Uyarı | Yaw hedefi sabitken takip hatası RMS > 10°. Dönüş sırasında ve dönüşten sonraki 2 sn sayılmaz |
| `ATT_SUDDEN_JUMP` | Kritik | > 400 °/s ani tutum değişimi: çarpma, pervane kopması adayı |

Çarpma varsa takip hatası çarpmadan önceki veriyle hesaplanır, böylece çarpmanın kendisi "PID kötü" diye yorumlanmaz.

## EKF (`ekf`)

**Veri:** `XKF4`/`NKF4` (SV, SP, SH, SM test oranları), PX4 `estimator_status`.

| Kod | Seviye | Kural |
|---|---|---|
| `EKF_INNOVATION_HIGH` | Uyarı | Test oranı > 1.0: ölçüm reddedildi |
| `EKF_RATIO_ELEVATED` | Bilgi / Uyarı | Sürenin %20'sinden fazlasında > 0.5: sensör sorunu eğilimi. Hangi oran yüksekse ilgili sensör söylenir (SM → pusula, SP/SV → GPS, SH → baro) |
| `EKF_LANE_SWITCH` | Bilgi | EKF birincil çekirdek değiştirdi (IMU'lardan birinde sorun) |

## Güç (`power`)

| Kod | Seviye | Kural |
|---|---|---|
| `PWR_VCC_RANGE` | Uyarı | Kart besleme voltajı 4.8–5.3 V dışında |
| `PWR_VCC_UNSTABLE` | Uyarı | Vcc std > 0.08 V: güç modülü/BEC gürültüsü |
| `PWR_BROWNOUT` | Kritik | Log sonunda Vcc < 4.6 V ve log aniden bitiyor |
| `PWR_OVERCURRENT` | Uyarı | Kart güç bayraklarında aşırı akım |
| `PWR_USB_IN_FLIGHT` | Bilgi | Uçuşta USB bağlı görünüyor |

## Olaylar (`events`)

| Kod | Seviye | Kural |
|---|---|---|
| `EVT_FAILSAFE` | Kritik | Failsafe tetiklendi (radyo, batarya, GCS, EKF, GPS...). Neden Türkçe açıklanır |
| `EVT_CRASH` | Kritik | Crash check / free-fall. Öncesindeki 10 sn tüm grafiklerde vurgulanır |
| `EVT_ERROR` | Uyarı / Kritik | Çözülmemiş otopilot hata kodları (ERR alt sistem tablosu Türkçeye çevrilir) |
| `EVT_LOG_TRUNCATED` | Kritik | Araç havadayken (arm'lı, irtifa/gaz yüksek) log bitiyor: güç kesintisi veya çarpma |
| `EVT_FILE_TRUNCATED` | Bilgi | Dosyanın sonu yarım (son mesaj eksik) |
| `EVT_THRUST_LOSS` | Uyarı | "Potential Thrust Loss" mesajı |
| `EVT_NOTABLE_MESSAGES` | Bilgi | Önemli otopilot mesajları (PreArm, EKF, GPS, Failsafe...) |

---

## Sabit kanat (`plane`)

Yalnızca uçak loglarında çalışır. **Veri:** ArduPilot `ARSP` (veya `CTUN.As`) ve `TECS`; PX4 `airspeed_validated` ve `tecs_status`. Kalkış ve iniş dışarıda kalsın diye 10 m (`min_check_alt_m`) üstü değerlendirilir.

| Kod | Seviye | Kural |
|---|---|---|
| `PLANE_AIRSPEED_LOW` | Uyarı / Kritik | Hava hızı en az 1 sn minimumun %90'ının (`stall_margin`) altında. Minimum: `ARSPD_FBW_MIN` / `AIRSPEED_MIN` / `FW_AIRSPD_STALL` / `FW_AIRSPD_MIN`. Minimumun %75'inin altı kritik |
| `PLANE_AIRSPEED_BLOCKED` | Kritik | GPS yer hızı > 10 m/s iken hava hızı en az 5 sn < 3 m/s: tıkalı/donmuş pitot veya kopuk hortum |
| `PLANE_AIRSPEED_UNHEALTHY` | Uyarı | Otopilot hava hızı sensörünü en az 2 sn sağlıksız işaretledi |
| `PLANE_AIRSPEED_CALIBRATION` | Uyarı | Uçuş boyunca medyan \|hava hızı − yer hızı\| > 12 m/s: rüzgârla açıklanamaz, ölçek hatası |
| `PLANE_TECS_ALT_ERROR` | Uyarı / Kritik | TECS irtifa takibi RMS > 5 m / 10 m |
| `PLANE_TECS_SPEED_ERROR` | Uyarı / Kritik | TECS hız takibi RMS > 3 / 5 m/s |
| `PLANE_THROTTLE_SATURATED` | Uyarı | Uçuşun %30'undan fazlasında TECS gazı ≥ %95: itki yetersiz |

**Neden önemli:** Sabit kanatta en büyük risk hız kaybıdır (stall). Hava hızı sensörü arızalandığında kontrolcü yanlış ölçüme göre gaz ve yunuslama verir; bu doğrudan stall'a götürebilir.

---

## Güvenlik değerlendirmesi

Bu bölüm sağlık skorunu etkilemez. Ayrı bir **risk seviyesi** üretir: Düşük / Orta (1 uyarı) / Yüksek (kritik veya ≥2 uyarı). Bulgular saldırı **kanıtı değil**, inceleme gerektiren belirtilerdir. Çok yollu yansıma, parazit veya yetkili operatör eylemleri de benzer izler bırakabilir.

### GPS aldatma (`gps_spoofing`)

| Kod | Seviye | Kural |
|---|---|---|
| `SEC_GPS_IMU_MISMATCH` | Uyarı | GPS'ten türetilen hız değişimi, araç tutumundan (roll/pitch → yatay ivme) beklenen hız değişimiyle 10 sn pencerede 2 m/s'den fazla uyuşmuyor. GPS hareket ettiğini söylüyor ama araç eğilmiyor |
| `SEC_GPS_DRIFT` | Uyarı | Konum tutma modunda (Loiter/PosHold), kumanda merkezdeyken GPS konumu ≥10 sn boyunca tek yönde ≥10 m kayıyor |
| `SEC_GPS_BARO_MISMATCH` | Uyarı | GPS irtifası ile barometre irtifası (ofset düzeltilmiş) 15 m'den fazla ayrışıyor |
| `SEC_SAT_JUMP` | Bilgi | Uydu sayısında 1 sn içinde ≥5 artış |
| `SEC_GPS_TIME_JUMP` | Uyarı | GPS saati ile sistem saati arasında > 1 sn sıçrama |
| `SEC_IMPOSSIBLE_MOTION` | Bilgi | GPS'te > 30 m/s² yatay ivme |

### Komut denetimi (`command_audit`)

| Kod | Seviye | Kural |
|---|---|---|
| `SEC_PARAM_CHANGE_INFLIGHT` | Uyarı / Kritik | Uçuşta parametre değişti. Failsafe, geofence, arming gibi güvenlik parametreleriyse kritik. Beklenen değişiklikler `security.param_change_whitelist` ile hariç tutulur |
| `SEC_MISSION_CHANGED` | Uyarı | Görev uçuş sırasında yeniden yüklendi/değişti |
| `SEC_MULTIPLE_COMMAND_SOURCES` | Uyarı | Uçuşta birden fazla sistem kimliğinden komut |
| `SEC_UNEXPECTED_DISARM` | Kritik | Havadayken disarm |

### Mod değişiklikleri (`mode_changes`)

| Kod | Seviye | Kural |
|---|---|---|
| `SEC_MODE_NO_RC` | Uyarı | Mod değişti ama kumandanın mod anahtarları değişmedi: GCS veya harici komut. ArduPilot'ta `FLTMODE_CH`; PX4'te `RC_MAP_FLTMODE` ve tüm `RC_MAP_*_SW` (RTL, loiter, offboard ...) kanallarına bakılır |
| `SEC_MODE_REASON_MISMATCH` | Uyarı | Kayıtlı mod değişikliği nedeni "RC" ama RC verisi değişmemiş |
| `SEC_RETURN_NO_FAILSAFE` | Bilgi | Failsafe olmadan RTL/LAND'e geçiş |

### Bağlantı yapılandırması (`link_security`)

| Kod | Seviye | Kural |
|---|---|---|
| `SEC_SIGNING_OFF` | Bilgi | PX4 `MAV_SIGN_CFG=0`: araç imzasız MAVLink komutlarını kabul eder |
| `SEC_MAVLINK1_LINK` | Bilgi | ArduPilot `SERIALn_PROTOCOL=1` (USB hariç) veya PX4 `MAV_PROTO_VER=1`: MAVLink1 imzalanamaz. Eski donanım yazılımında (Copter < 3.5 ...) güncelleme önerilir |

### Telemetri logu denetimi (`fla tlog`)

Yer istasyonunun `.tlog` kaydı, uçuş logunda görünmeyen bağlantı bilgisini içerir: her paketin MAVLink sürümü,
MAVLink2 paketinin imzalı olup olmadığı ve komutu gönderen sistem/bileşen kimliği (sysid/compid). İmzanın
kriptografik doğruluğu kontrol edilmez (anahtar gerekir).

| Kod | Seviye | Kural |
|---|---|---|
| `SEC_TLOG_UNSIGNED` | Uyarı | MAVLink2 paketlerinin hiçbiri imzalı değil |
| `SEC_TLOG_MIXED_SIGNING` | Uyarı / Kritik | İmzalı akışta imzasız paket var; imzasız **komut** varsa kritik (imzalama zorunlu değil, enjeksiyon mümkün) |
| `SEC_TLOG_UNKNOWN_SOURCE` | Kritik | GCS heartbeat'i göndermeyen ve araç olmayan bir kaynaktan komut (mod, görev, parametre, arm ...) |
| `SEC_TLOG_MULTIPLE_GCS` | Uyarı | Birden fazla GCS sistem kimliği komut gönderdi |
| `SEC_TLOG_CRITICAL_CMD` | Uyarı | Uçuşu sonlandırma, yeniden başlatma veya imza anahtarı komutu |
| `SEC_TLOG_MAVLINK1` | Bilgi | Paketlerin %1'inden fazlası MAVLink1 |
| `SEC_TLOG_PARAM_SET` | Bilgi | Telemetri üzerinden yapılan parametre değişiklikleri |

Yalnızca veri isteyen komutlar (`REQUEST_MESSAGE`, `SET_MESSAGE_INTERVAL` ...) komut sayılmaz. Kritik bulgu
varsa `fla tlog` 2 çıkış koduyla biter.

---

## ML anomali tespiti (`--ml`)

Havada geçen süre 10 Hz'e örneklenir. 22 kanal kullanılır: takip hataları, açısal hız, titreşim, clip hızı, motor farkı, göreli gaz, hücre voltajı değişim hızı, göreli akım, GPS sıçraması, hız, uydu, HDOP, fix kaybı, EKF oranı, Vcc sapması, manyetik alan sapması, dikey hız. 2 sn pencerelerde (1 sn adım) ortalama, standart sapma ve mutlak maksimum çıkarılır.

Araca veya konuma göre seviyesi değişen kanallar (gaz, akım, alan şiddeti, uydu sayısı) uçuşun kendi medyanına göre normalize edilir. Model "bu araç için olağan dışı" değişimleri arar.

Titreşim kanalları otopilotun uyarı eşiğine bölünerek birimsizleştirilir (PX4 ve ArduPilot ölçekleri farklıdır).

**Hazır model:** pakette 30 gerçek, sağlıklı PX4 uçuşu (PX4 Flight Review) ve 16 sentetik uçuşun pencere öznitelikleri gelir. İlk `--ml` çalıştırmasında model (`iforest`, `autoencoder` ...) bu veriyle eğitilip önbelleğe alınır. Model dosyası yerine veri dağıtıldığı için her sklearn sürümünde çalışır. 60 etiketli gerçek logda çapraz doğrulamayla ölçülen AUC 0.90–0.93'tür. Yalnızca sentetik veriyle eğitilen model gerçek loglarda ayrım yapamıyordu (AUC 0.50). Kendi aracınızın normal uçuşlarıyla `fla ml train` en iyi sonucu verir.

Skor 0–1 arasıdır: 0.5 = eğitimdeki normal uçuşların en uç %1'i. Eşik 0.6 (`ml.score_threshold`). Eğitim aralığının çok dışına çıkan değerler her modelde yüksek skor alır (aralık koruması). `ML_ANOMALY` bulgusu en çok sapan 3 sinyali listeler ve skoru etkilemez.

## Sürü (`fla swarm`)

| Kod | Seviye | Kural |
|---|---|---|
| `SWARM_SEPARATION` | Kritik | İki araç havadayken 3B mesafe < `--min-sep` (varsayılan 3 m) |
| `SWARM_FORMATION_ERROR` | Uyarı | Araç formasyondaki yerinden RMS > 5 m (`swarm.formation_warn_m`) saptı |
| `SWARM_WEAKEST` | Uyarı / Kritik | En düşük skorlu araç (skor < 80) |
| `SWARM_SYNC_APPROX` | Bilgi | GPS zamanı olmayan loglar arm anına göre hizalandı |
