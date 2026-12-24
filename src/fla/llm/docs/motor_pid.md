# Motorlar, ağırlık merkezi ve PID

## Motor dengesizliği (MOT_IMBALANCE MOT_COG_OFFSET MOT_YAW_IMBALANCE)
Farkın deseni nedeni söyler. Diğer motorlar birbirine yakınken tek bir motor yüksek çalışıyorsa o motor zayıflamıştır (yatak aşınması, hasarlı pervane, ESC sorunu). Aynı taraftaki iki motor birlikte yüksekse ağırlık merkezi o tarafa kaymıştır. Aynı yönde dönen çapraz motorlar birlikte yüksekse yaw dengesizliği vardır (eğik motor, pervane yönü).

## Motor doygunluğu (MOT_SATURATION)
Motor çıkışlarının maksimum PWM'e dayanması kontrol payının kalmadığını gösterir; araç sert manevrada veya rüzgârda tutumu koruyamaz.

## Yüksek hover gazı (MOT_HOVER_THROTTLE_HIGH)
Hover gazının %60-70 üstü olması aracın ağır veya güçsüz olduğunu gösterir. İtki/ağırlık oranı en az 2:1 olmalıdır. Daha büyük pervane, daha güçlü motor veya yük azaltma gerekir. ArduPilot MOT_THST_HOVER, PX4 MPC_THR_HOVER öğrenilen değeri yansıtır.

## Salınım (ATT_OSCILLATION)
Tutum veya açısal hızda belirli frekansta (genellikle 5-20 Hz) süren salınım, hedef sabitken de devam ediyorsa PID kazançlarının (özellikle P ve D) fazla yüksek olduğunu gösterir. ArduPilot'ta ATC_RAT_RLL_P/D, ATC_RAT_PIT_P/D değerlerini %10-20 düşürün veya AutoTune yapın; PX4'te MC_ROLLRATE_P/D, MC_PITCHRATE_P/D.

## Rüzgâr sınırı (ATT_WIND_LIMIT)
Konum tutan multikopter rüzgâra karşı yatar. Eğim sınırına (ArduPilot ANGLE_MAX, 4.7 ve sonrası ATC_ANGLE_MAX; PX4 MPC_TILTMAX_AIR) dayandıysa rüzgâr payı kalmamıştır; buna rağmen ters yöne sürükleniyorsa rüzgâr aracın yenebileceğinden güçlüdür. Rüzgâr azalınca uçun, dönüş yolunu rüzgâra göre planlayın; itki payı yeterliyse eğim sınırı artırılabilir.

## Takip hatası (ATT_TRACKING_ERROR ATT_YAW_TRACKING)
İstenen ve gerçek açı arasındaki büyük fark kazançların düşük olduğunu, rüzgârın aracın kapasitesini aştığını veya motor doygunluğunu gösterir. Yalnızca otopilotun açı izlediği modlarda ölçülür; ACRO gibi dönüş hızı izlenen veya uçakta MANUAL gibi pilotun doğrudan sürdüğü modlar değerlendirilmez.

## Ani tutum değişimi (ATT_SUDDEN_JUMP)
Kısa sürede çok büyük tutum değişimi çarpışma, pervane kopması veya motor durmasının işareti olabilir.

## ESC aşırı ısınması (ESC_TEMP_HIGH)

DShot/BLHeli_32/AM32 ESC'ler telemetriyle sıcaklık bildirir. 85 °C üstü uyarı, 105 °C üstü kritik kabul edilir; çoğu ESC 110-140 °C civarında termal korumaya girip motoru yavaşlatır ve araç aniden itki kaybeder. Tek bir ESC'nin diğerlerinden 20 °C'den fazla sıcak olması o motora özgü bir soruna işaret eder: sürtünen yatak, hasarlı veya büyük pervane, sargı kısa devresi ya da ESC'nin hava akışı almaması. Tüm ESC'ler sıcaksa araç ağırdır veya pervane-motor-ESC eşleşmesi zorlayıcıdır.

## ESC RPM dengesizliği (ESC_RPM_IMBALANCE)

Hover'da tüm motorların yaklaşık aynı itkiyi üretmesi gerekir. Bir motorun RPM'i medyandan %8'den fazla sapıyorsa o motor/pervane çiftinin verimi farklıdır. Yüksek RPM genellikle hasarlı, kırık uçlu veya küçük/düşük adımlı pervane; düşük RPM büyük/yüksek adımlı pervane veya zorlanan motor demektir. Yük bir tarafa kaydığında motorlar ikişer ikişer ayrılır; bu durum ESC sorunu sayılmaz, MOT_COG_OFFSET olarak bildirilir.

## ESC senkron kaybı (ESC_RPM_DROPOUT)

Havadayken diğer motorlar dönerken bir ESC'nin 0 RPM bildirmesi desync (senkron kaybı), motor durması veya telemetri kesintisidir. Komut verildiği hâlde uçuş boyunca hiç dönmeyen motor da böyle bildirilir. Aynı anda tutum bozulması veya irtifa kaybı varsa gerçek motor durmasıdır. BLHeli ayarlarında motor timing ve demag compensation yükseltilebilir, ESC firmware'i güncellenmeli, motor-ESC kabloları ve lehimler kontrol edilmelidir. RPM tabanlı harmonik notch (INS_HNTCH_MODE=3) ESC telemetrisi güvenilir olduğunda en iyi sonucu verir; telemetri hata oranı yüksekse (ESC_TELEM_ERRORS) gaz tabanlı moda (1) dönülmelidir.
