# Analizler

Bu belge her kontrolün **ne yaptığını**, **hangi veriyi kullandığını**, **eşiğini** ve **neden önemli olduğunu** anlatır. Eşikler `thresholds.yaml` içindedir (`fla config init` ile kopyalayıp değiştirebilirsiniz). Parantez içindeki anahtarlar o dosyadaki adlardır.

Seviyeler:

* **Kritik**: uçuş güvenliğini doğrudan tehdit eder. Skordan −20.
* **Uyarı**: düzeltilmesi gereken sorun. Skordan −7.
* **Bilgi**: bilgilendirme, skoru etkilemez.

Çoğu kontrol yalnızca **havada geçen süreye** bakar (arm'lı ve otopilotun iniş algılayıcısına göre yerde değil; bu kayıt yoksa kalkışa göre `flight.airborne_alt_m` = 1 m üstü, irtifa da yoksa gaz > `flight.airborne_throttle`). Rover'da arm'lı süre kullanılır. Çok motorluda gaz en az 5 sn (`flight.idle_min_s`) %5'in (`flight.idle_throttle`) altında kalırsa ve araç yerdeyse, otopilot inişi algılamamış olsa da (güçlü titreşimde olur) o süre havada sayılmaz. Böylece yerdeki gürültü yanlış alarm üretmez. Gereken veri logda yoksa modül atlanır ve raporun "Atlanan modüller" kısmında nedeni yazılır.

**Araç tipi:** motor dengesi/hover kontrolleri yalnızca multikopterde çalışır. Tutum kontrolü rover'da çalışmaz. Uçakta yatış sınırı `ROLL_LIMIT_DEG` / `LIM_ROLL_CD` parametresinin 1.5 katıdır (en az 90°). Varsayılan ML modeli yalnızca multikopter uçuşlarıyla eğitildiği için uçak ve rover loglarında atlanır; bu araçlar için `fla ml train` ile kendi modelinizi eğitin.

---

## Titreşim (`vibration`)

**Veri:** ArduPilot `VIBE` (VibeX/Y/Z, Clip0-2). PX4'te ham ivmeölçerden (`sensor_combined`) 5 Hz yüksek geçiren filtre ve kayan RMS ile eşdeğer metrik hesaplanır. FFT için `IMU` (ham ivme) veya ArduPilot toplu örnekleme (`ISBH/ISBD`) kullanılır.

| Kod | Seviye | Kural |
|---|---|---|
| `VIB_HIGH_X/Y/Z` | Uyarı / Kritik | Eksen titreşimi uçuşun en az %5'inde (`sustained_fraction`) 30 m/s² (`warn`) / 60 m/s² (`critical`) üstünde. PX4'te 10 / 20 m/s² (`px4_warn`, `px4_critical`): metrik filtrelenmiş `sensor_combined`'dan türetildiği için daha düşük ölçeklidir; değerler Flight Review'daki etiketli uçuşlardan seçildi |
| `VIB_CLIPPING` | Uyarı / Kritik | Clip sayacı uçuşta arttı: ivmeölçer ±16 g sınırına ulaştı, ivme verisi kesildi. Artış ≥ 100 ise (`clip_increase_critical`) kritik |
| `VIB_Z_DOMINANT` | Bilgi | Z ortalaması X/Y'nin 1.6 katı (`z_dominance_ratio`) ve ≥15 m/s²: pervane dengesizliği veya sert montaj belirtisi |
| `VIB_FFT_PEAK` | Bilgi / Uyarı | 20 Hz üstünde (`fft_min_freq_hz`) medyanın 6 katından (`fft_min_peak_ratio`) güçlü tepe. Harmonik notch parametre önerisi (`INS_HNTCH_*`) verilir. ESC RPM telemetrisi varsa tepenin motor dönüşünün kaçıncı harmoniği olduğu bulunur: örtüşürse RPM tabanlı notch (`INS_HNTCH_MODE=3`, PX4: `IMU_GYRO_DNF_EN`), örtüşmezse gövde rezonansı ve sabit notch önerilir |

**Neden önemli:** Yüksek titreşim EKF'in ivmeölçere güvenini bozar. Araç irtifa tutamaz, aşırı durumda tırmanarak kontrolden çıkabilir.

## Batarya (`battery`)

**Veri:** `BAT` / `CURR` (ArduPilot), `battery_status` (PX4). Hücre sayısı sırasıyla şuradan alınır: `battery.cells` ayarı, PX4 `BAT1_N_CELLS`, ArduPilot failsafe voltajı (`BATT_LOW_VOLT`, `BATT_CRT_VOLT`), başlangıç voltajı (`cell_full_v` = 4.2 V/hücre). Ölçülen voltajla bağdaşmayan sayı ve `BATT_LOW_VOLT`'un ayarlanmamış varsayılanı (10.5 V) kullanılmaz.

| Kod | Seviye | Kural |
|---|---|---|
| `BAT_LOW_CELL` | Uyarı / Kritik | Yük altında hücre başı voltaj 2 sn boyunca (`low_cell_window_s`) < 3.5 V (`cell_warn_v`) / < 3.3 V (`cell_critical_v`). Kısa çökmeler `BAT_SAG` olarak raporlanır. Li-ion için `--profile liion` |
| `BAT_SAG` | Uyarı | 1 sn'lik akım ve voltaj değişimlerinden iç direnç tahmin edilir. Yüksek akımda (%99'luk) beklenen düşüş hücre başı 0.25 V'u (`sag_drop_v_per_cell`) aşarsa bulgu verilir: yaşlı/soğuk batarya |
| `BAT_SENSOR_NOISE` | Uyarı | Voltaj örnekten örneğe rastgele değişiyor (ardışık farkların medyanı > %8, `voltage_noise_max`): voltaj girişi boşta. Bu durumda diğer batarya kontrolleri yapılmaz |
| `BAT_VOLTAGE_INVALID` | Bilgi | Uçuşta ortanca hücre voltajı < 2.0 V (`cell_impossible_v`): bu voltajla uçulamaz, ölçüm yanlıştır (giriş bağlı veya kalibre değil). Bu durumda diğer batarya kontrolleri yapılmaz |
| `BAT_NO_CURRENT` | Bilgi | Uçuşun %95'inde akım ≤ 0.5 A (`current_zero_eps_a`) veya otopilot akımı hiç ölçmüyor (yalnızca voltaj): akım sensörü yok ya da yapılandırılmamış; mAh ve kalan süre hesaplanamaz |
| `BAT_CONSUMPTION` | Bilgi | Havadaki ortalama akım ve mAh/dk. Kapasite parametresi varsa ve havada ≥ 30 sn geçtiyse (`endurance_min_flight_s`) kapasitenin %80'ine göre tahmini uçuş süresi |
| `BAT_HOT` | Uyarı | Batarya sıcaklığı > 60 °C (`temp_warn_c`) |

## Motorlar (`motors`)

**Veri:** `RCOU` (motor kanalları `SERVOn_FUNCTION` → `FRAME_CLASS` → sezgisel sırasıyla belirlenir), PX4 `actuator_motors` (yoksa `actuator_outputs`; motor sayısı `CA_ROTOR_COUNT` veya `MAV_TYPE`). Değerlendirme **hover** anlarında yapılır (|dikey hız| < 0.5 m/s, eğim < 15°, ≥3 sn).

| Kod | Seviye | Kural |
|---|---|---|
| `MOT_IMBALANCE` | Uyarı / Kritik | Diğer motorlar birbirine yakınken tek bir motor hover'da ortalamadan %10 (`hover_imbalance_warn`) / %20 fazla çalışıyor: o motor/ESC/pervane zayıf. Altı ve sekiz motorda, tek motora bağlanamayan %20'den büyük fark da uyarı verir |
| `MOT_COG_OFFSET` | Uyarı | Dört motorda ön-arka ve sağ-sol motor grupları arasındaki fark birlikte %20'yi (`cog_group_imbalance_warn`) aşıyor: ağırlık merkezi yüksek çalışan tarafa kaymış |
| `MOT_YAW_IMBALANCE` | Uyarı | CW ve CCW motor grupları arasında %15 (`yaw_group_imbalance_warn`) fark: eğik motor veya yanlış pervane. Sağlıklı gerçek uçuşlarda bu fark medyan %8'dir |
| `MOT_SATURATION` | Uyarı / Kritik | Uçuşun %2'sinden / %10'undan fazlasında bir motor maks PWM'e 50 µs'den yakın: kontrol payı kalmamış |
| `MOT_HOVER_THROTTLE_HIGH` | Uyarı | Hover gazı > 0.6 (`hover_throttle_warn`): araç ağır veya güçsüz (itki/ağırlık < 2) |

## ESC telemetrisi (`esc`)

**Veri:** ArduPilot `ESC` mesajı veya PX4 `esc_status` konusu (DShot/BLHeli_32/AM32/KISS telemetrisi: RPM, voltaj, akım, sıcaklık, hata oranı). ESC telemetrisi yoksa modül atlanır.

| Kod | Seviye | Kural |
|---|---|---|
| `ESC_TEMP_HIGH` | Uyarı / Kritik | ESC sıcaklığı ≥2 sn boyunca 85 °C (`temp_warn_c`) / 105 °C (`temp_critical_c`) üstünde. Tek ESC diğerlerinden 20 °C'den fazla sıcaksa sorun o motora özgü kabul edilir |
| `ESC_RPM_IMBALANCE` | Uyarı / Kritik | Hover'da tek bir motorun tipik (ortanca) RPM'i diğerlerinden %8 / %15 sapıyor: hasarlı/yanlış pervane veya zorlanan motor. Motorlar gruplar hâlinde ayrılıyorsa (yük kayması) bulgu verilmez |
| `ESC_RPM_DROPOUT` | Kritik | Havadayken diğer motorlar dönerken bir ESC ≥0.3 sn (`dropout_min_s`) 0 RPM bildiriyor: desync, motor durması veya telemetri kesintisi. Uçuş boyunca hiç dönmeyen motor da, çıkışına komut veriliyorsa, bulunur. Otopilotun o anda en düşük devri istediği (çıkış < %20, `dropout_min_output`) motor sayılmaz |
| `ESC_TELEM_ERRORS` | Uyarı | Uçuş boyunca medyan telemetri hata oranı > %10 |

## GPS (`gps`)

| Kod | Seviye | Kural |
|---|---|---|
| `GPS_NO_FIX` | Uyarı | GPS bağlı ama uçuş boyunca hiç 3D fix alınamadı (kapalı alanda beklenir) |
| `GPS_FIX_LOST` | Uyarı / Kritik | Arm'lıyken alınmış 3D fix kayboldu. En uzun kayıp ≥ 2 sn (`min_bad_duration_s`) ise kritik |
| `GPS_LOW_SATS` | Uyarı | Uydu sayısı < 6 (`min_sats_warn`) |
| `GPS_HIGH_HDOP` | Uyarı | HDOP > 2.0 (`hdop_warn`) |
| `GPS_JUMP` | Uyarı | Ardışık noktalar arası hız > 50 m/s (`max_speed_mps`; uçakta 3 katı): glitch |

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
| `ATT_OSCILLATION` | Uyarı / Kritik | PID kazançları (P/D) fazla yüksek. İki yoldan bulunur: (1) 2–15 Hz aralığında jiroskop/takip hatası spektrumunda medyanın 8 katı tepe ve ≥1° genlik; (2) hedef sabitken jiroskop 2 sn'lik pencerelerin en az %20'sinde (`osc_min_fraction`) 15 °/s'den (`osc_rate_rms_dps`) fazla, 2–40 Hz'de salınıyor |
| `ATT_TRACKING_ERROR` | Uyarı / Kritik | Roll/pitch istenen-gerçek farkı RMS > 4° / 6° veya %99'luk > 15°: kazançlar düşük, rüzgâr veya motor doyumu. Aracın hedefi doğal tepki gecikmesiyle (en çok 0.25 sn) izlemesi hata sayılmaz |
| `ATT_YAW_TRACKING` | Uyarı | Yaw hedefi sabitken takip hatası RMS > 10°. Dönüş sırası ve sonrasındaki yakalama süresi (2 sn + kalan açı / 30 °/s, `yaw_catch_up_dps`) sayılmaz |
| `ATT_WIND_LIMIT` | Uyarı | Multikopter konum tutarken (kumanda merkezde) sürenin %20'sinden (`wind_limit_fraction`) fazlasında ve en az 10 sn eğim sınırına dayanıyor ve hep aynı yöne yatıyor: rüzgâr payı bitmiş. Ters yöne sürükleniyorsa rüzgâr aracın yenebileceğinden güçlüdür |
| `ATT_SUDDEN_JUMP` | Kritik | > 400 °/s ani tutum değişimi veya aşırı yatış (izin verilen açının 2 katı, en az 60°; uçakta yukarıdaki sınır): çarpma, pervane kopması adayı |

Takip hatası yalnızca otopilotun kaydedilen açıyı izlediği modlarda ölçülür. Multikopterde `ACRO`, `FLIP`, `THROW` ve
`TURTLE`; uçakta `MANUAL`, `STABILIZE`, `TRAINING`, `ACRO` ve `QACRO` dışarıda kalır: bu modlarda pilot yüzeyleri doğrudan
sürer veya açı değil dönüş hızı izlenir. Kontrolcünün devrede olmadığı `MANUAL` uçuşta salınım da PID sorunu sayılmaz.
ArduPlane'in yatay uçuşta yaw hedefi olarak yazdığı sabit 0 bir hedef değildir ve yok sayılır.

Çarpma varsa takip hatası çarpmadan önceki veriyle hesaplanır, böylece çarpmanın kendisi "PID kötü" diye yorumlanmaz.

ArduPilot varsayılan ayarda tutumu 10 Hz, jiroskobu 25 Hz kaydeder. Daha hızlı bir salınım bu kayıtların spektrumunda yanlış
(örtüşmüş) frekansta görünür ya da hiç görünmez, ama genliği kaybolmaz. Bu yüzden ikinci yolda frekans, açısal hız genliğinin
açı genliğine oranından hesaplanır (yaklaşık değerdir). 30 normal gerçek PX4 uçuşunda bu koşulu sağlayan pencerelerin oranı en çok
%6, kazancı fazla yüksek SITL uçuşlarında %100'dür.

## Sensör sağlığı (`sensors`)

**Veri:** otopilotun kendi sağlık bayrakları. ArduPilot'ta `IMU` (`AH`, `GH`), `BARO` (`Health`, 2025'ten beri `H`) ve `MAG`
(`Health`); PX4'te `sensors_status_imu` ile, kaydedildiyse `sensors_status_baro` ve `sensors_status_mag`. Log bu bayrakları
içermiyorsa modül atlanır. Yalnızca havadayken en az 0.5 sn (`min_fault_s`) süren arızalar raporlanır.

| Kod | Seviye | Kural |
|---|---|---|
| `SENSOR_ACCEL_FAIL` | Kritik | Bir ivmeölçer sağlıksız işaretlendi veya dondu: üç ekseni en az 1 sn hiç değişmedi |
| `SENSOR_GYRO_FAIL` | Kritik | Bir jiroskop sağlıksız işaretlendi veya dondu |
| `SENSOR_BARO_FAIL` | Uyarı / Kritik | Bir barometre sağlıksız işaretlendi. Aynı anda çalışan başka barometre yoksa kritik |
| `SENSOR_MAG_FAIL` | Uyarı / Kritik | Bir pusula sağlıksız işaretlendi. Aynı anda çalışan başka pusula yoksa kritik |

Donma denetimi ArduPilot loglarında yapılır; PX4 donmuş sensörü kendisi sağlıksız işaretler. Kapatılmış sensör
(`COMPASS_USE2 = 0`, `INS_USE3 = 0`, PX4'te önceliği 0 olan) ne arıza ne de yedek sayılır. Takılı olmayan sensör de
sayılmaz. ArduPilot aynı arızayı `ERR` kaydı olarak da yazar; bu durumda ayrıca `EVT_ERROR` verilmez.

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
| `PWR_VCC_RANGE` | Uyarı | Kart besleme voltajı 4.8–5.5 V dışında (`vcc_min`, `vcc_max`). 3 V altı değer ölçüm sayılmaz: kart bu voltajda log yazamaz |
| `PWR_VCC_UNSTABLE` | Uyarı | Uçuş boyunca tepeden tepeye oynama > 0.30 V (`vcc_ripple_warn_v`): güç modülü/BEC sorunu. 0.10–0.15 V olağandır |
| `PWR_BROWNOUT` | Kritik | Log sonunda Vcc < 4.6 V ve log aniden bitiyor |
| `PWR_OVERCURRENT` | Uyarı | Kart güç bayraklarında aşırı akım |
| `PWR_USB_IN_FLIGHT` | Bilgi | Uçuşta USB bağlı görünüyor |

## Olaylar (`events`)

| Kod | Seviye | Kural |
|---|---|---|
| `EVT_FAILSAFE` | Kritik / Uyarı / Bilgi | Failsafe tetiklendi (radyo, batarya, GCS, EKF, GPS...). Neden Türkçe açıklanır. Yerde tetiklendiyse uyarı. PX4'ün eylemsiz batarya uyarıları ("RETURN ADVISED") uçuşta uyarı, yerde bilgi |
| `EVT_CRASH` | Kritik | Crash check / free-fall. Öncesindeki 10 sn tüm grafiklerde vurgulanır |
| `EVT_ERROR` | Uyarı / Bilgi | Çözülmemiş otopilot hata kodları (ERR alt sistem tablosu Türkçeye çevrilir) ve PX4'ün hata seviyesindeki mesajları. Kalkıştan önce ve inişten sonra yazılanlar bilgi. PX4'ün parametre, telemetri, log ve görev planı kayıtları araç sağlığını göstermediği için uçuşta da bilgi |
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
| `SEC_GPS_POS_VEL_DRIFT` | Uyarı | GPS konumu, alıcının aynı anda bildirdiği (Doppler) hızdan ≥8 sn boyunca 0.5 m/s'den (`gps_pos_vel_drift_warn`, artı hızın %3'ü) fazla ayrışıyor. Otopilot konumu sabit tuttuğu için konumda görünmeyen yavaş kaydırmayı yakalar; tek bir sıçrama sayılmaz. 50 gerçek uçuşta en uzun aşım 2.4 sn'dir |
| `SEC_GPS_DRIFT` | Uyarı | Konum tutma modunda (Loiter/PosHold), kumanda merkezdeyken GPS konumu ≥10 sn boyunca tek yönde ≥10 m kayıyor. Eğim sınırında harekete karşı yatan araç rüzgârla gerçekten sürükleniyordur; bu durum `ATT_WIND_LIMIT` olarak bildirilir |
| `SEC_GPS_BARO_MISMATCH` | Uyarı | GPS irtifası ile barometre irtifası (ofset düzeltilmiş) 15 m'den fazla ayrışıyor |
| `SEC_SAT_JUMP` | Bilgi | Uydu sayısında 1 sn içinde ≥5 artış |
| `SEC_GPS_TIME_JUMP` | Uyarı | GPS saati ile sistem saati arasında > 1 sn sıçrama |
| `SEC_IMPOSSIBLE_MOTION` | Bilgi | GPS'te > 30 m/s² yatay ivme |

### Komut denetimi (`command_audit`)

| Kod | Seviye | Kural |
|---|---|---|
| `SEC_PARAM_CHANGE_INFLIGHT` | Uyarı / Kritik | Uçuşta parametre değişti. Failsafe, geofence, arming gibi güvenlik parametreleriyse kritik. Otopilotun kendi yazdığı ve AutoTune sırasında değişen parametreler sayılmaz; beklediğiniz diğer değişiklikleri `security.param_change_whitelist` ile hariç tutun |
| `SEC_MISSION_CHANGED` | Uyarı | Görev uçuş sırasında yeniden yüklendi/değişti |
| `SEC_MULTIPLE_COMMAND_SOURCES` | Bilgi / Uyarı | Uçuşta birden fazla kaynaktan komut. Araç dışında birden fazla sistem kimliği varsa uyarı |
| `SEC_UNEXPECTED_DISARM` | Kritik | Havadayken (≥ 2 m) disarm ve çarpma kaydı yok |

### Mod değişiklikleri (`mode_changes`)

| Kod | Seviye | Kural |
|---|---|---|
| `SEC_MODE_NO_RC` | Uyarı | Mod değişti ama kumandanın mod anahtarları değişmedi: GCS veya harici komut. ArduPilot'ta `FLTMODE_CH`; PX4'te `RC_MAP_FLTMODE` ve tüm `RC_MAP_*_SW` (RTL, loiter, offboard ...) kanallarına bakılır. PX4'te kesin kaynak `vehicle_command` kaydından bulunur: dış komutta sistem/bileşen kimliği yazılır, görevin kendi "eve dön" adımı sayılmaz |
| `SEC_MODE_REASON_MISMATCH` | Uyarı | Kayıtlı mod değişikliği nedeni "RC" ama RC verisi değişmemiş |
| `SEC_RETURN_NO_FAILSAFE` | Bilgi | Failsafe olmadan RTL/LAND'e geçiş |

### Bağlantı yapılandırması (`link_security`)

| Kod | Seviye | Kural |
|---|---|---|
| `SEC_SIGNING_OFF` | Bilgi | PX4 `MAV_SIGN_CFG=0`: araç imzasız MAVLink komutlarını kabul eder |
| `SEC_MAVLINK1_LINK` | Bilgi | ArduPilot `SERIALn_PROTOCOL=1` (USB hariç) veya PX4 `MAV_PROTO_VER=1`: MAVLink1 imzalanamaz. PX4 1.17'den beri bu değer kendiliğinden MAVLink2'ye geçtiği için bulgu sayılmaz. Eski donanım yazılımında (Copter < 3.5 ...) güncelleme önerilir |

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
| `SEC_TLOG_EMPTY` | Bilgi | Dosyada çözülebilen MAVLink paketi yok |

Yalnızca veri isteyen komutlar (`REQUEST_MESSAGE`, `SET_MESSAGE_INTERVAL` ...) komut sayılmaz. Kritik bulgu
varsa `fla tlog` 2 çıkış koduyla biter.

---

## ML anomali tespiti (`--ml`)

Havada geçen süre 10 Hz'e örneklenir. 22 kanal kullanılır: takip hataları, açısal hız, titreşim, clip hızı, motor farkı, göreli gaz, hücre voltajı değişim hızı, göreli akım, GPS sıçraması, hız, uydu, HDOP, fix kaybı, EKF oranı, Vcc sapması, manyetik alan sapması, dikey hız. 2 sn pencerelerde (1 sn adım) ortalama, standart sapma ve mutlak maksimum çıkarılır.

Araca veya konuma göre seviyesi değişen kanallar (gaz, akım, alan şiddeti, uydu sayısı) uçuşun kendi medyanına göre normalize edilir. Model "bu araç için olağan dışı" değişimleri arar.

Titreşim kanalları otopilotun uyarı eşiğine bölünerek birimsizleştirilir (PX4 ve ArduPilot ölçekleri farklıdır).

**Hazır model:** pakette 30 gerçek, sağlıklı PX4 uçuşu (PX4 Flight Review) ve 16 sentetik uçuşun pencere öznitelikleri gelir. İlk `--ml` çalıştırmasında model (`iforest`, `autoencoder` ...) bu veriyle eğitilip önbelleğe alınır. Model dosyası yerine veri dağıtıldığı için her sklearn sürümünde çalışır. Kendi aracınızın normal uçuşlarıyla `fla ml train` en iyi sonucu verir.

Eğitimde ve ayarda kullanılmamış 111 gerçek PX4 uçuşunda (60 normal, 51 problemli) ölçülen:

| Model | AUC (%95 güven aralığı) | En az bir `ML_ANOMALY` çıkan normal uçuş | En az bir `ML_ANOMALY` çıkan problemli uçuş |
|---|---|---|---|
| `iforest` (varsayılan) | 0.86 (0.78–0.93) | %15 | %73 |
| `ocsvm` | 0.85 (0.77–0.91) | %15 | %69 |
| `autoencoder` | 0.87 (0.80–0.93) | %38 | %78 |

Normal uçuşlardaki bulguların çoğu birkaç saniyelik tek bölgedir. Tek pencerelik sapmaları görmek istemiyorsanız `ml.min_duration_s` değerini 2.5 yapın (bir pencere 2 sn'dir).

Skor 0–1 arasıdır: 0.5 = modelin **görmediği** normal uçuşların en uç %1'i. Bu nokta eğitim sırasında bulunur: normal uçuşlar beş gruba ayrılır, her grup diğer dördüyle eğitilen modelle puanlanır. Eğitilen uçuşların kendi puanları kullanılsaydı yeni bir normal uçuş kolayca eşiği aşardı. Eşik 0.6 (`ml.score_threshold`). Eğitim aralığının çok dışına çıkan değerler her modelde yüksek skor alır (aralık koruması). `ML_ANOMALY` bulgusu en çok sapan 3 sinyali listeler ve skoru etkilemez.

## Sürü (`fla swarm`)

| Kod | Seviye | Kural |
|---|---|---|
| `SWARM_SEPARATION` | Kritik | İki araç havadayken 3B mesafe < `--min-sep` (varsayılan 3 m) |
| `SWARM_FORMATION_ERROR` | Uyarı | Araç formasyondaki yerinden RMS > 5 m (`swarm.formation_warn_m`) saptı |
| `SWARM_WEAKEST` | Uyarı / Kritik | En düşük skorlu araç (skor < 80) |
| `SWARM_NO_OVERLAP` | Uyarı | Loglar aynı anda kaydedilmemiş; ortak zamanı olmayan araç mesafe ve formasyon hesabına katılmaz |
| `SWARM_SYNC_APPROX` | Bilgi | GPS zamanı olmayan loglar arm anına, arm kaydı da yoksa log başlangıcına göre hizalandı |
