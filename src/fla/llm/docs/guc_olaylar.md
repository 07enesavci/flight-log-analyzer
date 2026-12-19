# Güç, olaylar ve failsafe

## Kart besleme voltajı (PWR_VCC_RANGE PWR_VCC_UNSTABLE PWR_BROWNOUT)
Uçuş kontrol kartı Vcc'si 4.8-5.3 V arasında ve kararlı olmalıdır. Dalgalanma servo/yük kaynaklı gürültüye veya yetersiz BEC'e işaret eder. Voltajın aniden düşmesi ve logun yarıda kesilmesi brownout (kartın gücünün gitmesi) olabilir; ayrı ve yeterli akımlı bir güç modülü, yedek besleme kullanın.

## Failsafe (EVT_FAILSAFE)
Failsafe; kumanda sinyali kaybı (radio), batarya, GCS bağlantısı, EKF veya geofence nedeniyle tetiklenir ve aracı RTL/LAND gibi güvenli bir moda alır. Log'daki ERR mesajlarının alt sistem kodları nedeni gösterir (ör. Subsys 5 radio, 6 batarya, 16 EKF).

## Çarpışma ve itki kaybı (EVT_CRASH EVT_THRUST_LOSS)
ArduPilot çarpışma kontrolü, araç belirli süre kontrolsüz kaldığında motorları durdurur ve CRASH_CHECK hatası kaydeder. 'Potential Thrust Loss' mesajı bir motorun maksimuma dayandığını ve itki kaybı olabileceğini gösterir.

## Log kesilmesi (EVT_LOG_TRUNCATED EVT_FILE_TRUNCATED)
Araç arm'lı iken log bitiyorsa güç kesintisi, kart çökmesi veya SD kart sorunu olabilir. SD kartı değiştirmek ve güç beslemesini kontrol etmek önerilir.
