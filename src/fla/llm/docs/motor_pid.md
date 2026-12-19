# Motorlar, ağırlık merkezi ve PID

## Motor dengesizliği (MOT_IMBALANCE MOT_COG_OFFSET MOT_YAW_IMBALANCE)
Hover'da bir motorun ortalamadan sürekli yüksek PWM ile çalışması o motorun zayıfladığını (yatak aşınması, hasarlı pervane, ESC sorunu) veya ağırlık merkezinin o tarafa kaydığını gösterir. Karşılıklı motor çiftlerinin aynı yönde sapması ağırlık merkezi kaymasına, aynı dönüş yönündeki motorların sapması yaw dengesizliğine (eğik motor, pervane yönü) işaret eder.

## Motor doygunluğu (MOT_SATURATION)
Motor çıkışlarının maksimum PWM'e dayanması kontrol payının kalmadığını gösterir; araç sert manevrada veya rüzgârda tutumu koruyamaz.

## Yüksek hover gazı (MOT_HOVER_THROTTLE_HIGH)
Hover gazının %60-70 üstü olması aracın ağır veya güçsüz olduğunu gösterir. İtki/ağırlık oranı en az 2:1 olmalıdır. Daha büyük pervane, daha güçlü motor veya yük azaltma gerekir. ArduPilot MOT_THST_HOVER, PX4 MPC_THR_HOVER öğrenilen değeri yansıtır.

## Salınım (ATT_OSCILLATION)
Tutum veya açısal hızda belirli frekansta (genellikle 5-20 Hz) süren salınım, PID kazançlarının (özellikle P ve D) fazla yüksek olduğunu gösterir. ArduPilot'ta ATC_RAT_RLL_P/D, ATC_RAT_PIT_P/D değerlerini %10-20 düşürün veya AutoTune yapın; PX4'te MC_ROLLRATE_P/D, MC_PITCHRATE_P/D.

## Takip hatası (ATT_TRACKING_ERROR ATT_YAW_TRACKING)
İstenen ve gerçek açı arasındaki büyük fark kazançların düşük olduğunu, rüzgârın aracın kapasitesini aştığını veya motor doygunluğunu gösterir.

## Ani tutum değişimi (ATT_SUDDEN_JUMP)
Kısa sürede çok büyük tutum değişimi çarpışma, pervane kopması veya motor durmasının işareti olabilir.
