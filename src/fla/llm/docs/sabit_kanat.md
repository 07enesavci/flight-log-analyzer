# Sabit kanat

## Düşük hava hızı ve stall riski (PLANE_AIRSPEED_LOW)
Hava hızı stall hızının altına inerse kanat taşımayı kaybeder ve uçak irtifa kaybeder ya da devrilir. Minimum hız ArduPilot'ta AIRSPEED_MIN (eski adı ARSPD_FBW_MIN), PX4'te FW_AIRSPD_MIN ile verilir ve stall hızının en az %20 üstünde olmalıdır. Dönüşte stall hızı artar: 60° yatışta yaklaşık 1,4 katına çıkar. Olası nedenler: yetersiz itki, fazla dik tırmanma, hıza değil irtifaya öncelik veren TECS ayarı (TECS_SPDWEIGHT, FW_T_SPDWEIGHT).

## Hava hızı sensörü (PLANE_AIRSPEED_BLOCKED PLANE_AIRSPEED_UNHEALTHY PLANE_AIRSPEED_CALIBRATION)
Uçak GPS'e göre ilerlerken hava hızının sıfıra yakın kalması tıkalı veya donmuş pitot tüpünü ya da kopmuş hortumu gösterir. Hava hızı ile yer hızı arasında uçuş boyunca süren büyük fark rüzgârla açıklanamaz; ölçek katsayısı hatalıdır (ArduPilot: ARSPD_RATIO, uçuşta otomatik ayar için ARSPD_AUTOCAL=1; PX4: ASPD_SCALE_1). Uçuştan önce pitot tüpüne hafifçe üfleyip değerin arttığını görün. Güvenilmeyen sensör ArduPilot'ta ARSPD_USE=0, PX4'te ASPD_PRIMARY=0 ile kullanım dışı bırakılabilir.

## TECS irtifa ve hız takibi (PLANE_TECS_ALT_ERROR PLANE_TECS_SPEED_ERROR PLANE_THROTTLE_SATURATED)
TECS gaz ile yunuslamayı birlikte kullanarak irtifa ve hızı yönetir. Gaz uçuşun büyük bölümünde maksimumdaysa itki yetersizdir; irtifa veya hız hatası ayarla giderilemez, ağırlığı azaltın ya da itkiyi artırın. Gazda pay varken hata büyükse ArduPilot'ta TECS_TIME_CONST, TECS_PTCH_DAMP, TECS_SPDWEIGHT ve TRIM_THROTTLE; PX4'te FW_T_ALT_TC, FW_T_SPDWEIGHT ve FW_THR_TRIM ayarlarını gözden geçirin.
