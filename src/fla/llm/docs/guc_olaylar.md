# Güç, olaylar ve failsafe

## Kart besleme voltajı (PWR_VCC_RANGE PWR_VCC_UNSTABLE PWR_BROWNOUT)
Uçuş kontrol kartı Vcc'si 4.8-5.5 V arasında ve kararlı olmalıdır; uçuş boyunca 0.10-0.15 V oynama olağandır, 0.30 V üstü sorundur. Dalgalanma servo/yük kaynaklı gürültüye veya yetersiz BEC'e işaret eder. Voltajın aniden düşmesi ve logun yarıda kesilmesi brownout (kartın gücünün gitmesi) olabilir; ayrı ve yeterli akımlı bir güç modülü, yedek besleme kullanın.

## Kart güç bayrakları (PWR_OVERCURRENT PWR_USB_IN_FLIGHT)
ArduPilot'un POWR mesajındaki bayraklar kart güç çıkışlarının durumunu gösterir. Aşırı akım bayrağı, çevre birimi hattında kısa devre veya fazla akım çeken bir cihaz (telemetri, GPS, kamera) olduğunu gösterir; çıkış kapanırsa o hattaki cihazlar uçuşta devre dışı kalır. USB bayrağı uçuşta açıksa USB kablosu takılı kalmıştır; USB beslemesi Vcc ölçümünü yanıltabilir.

## Failsafe (EVT_FAILSAFE)
Failsafe; kumanda sinyali kaybı (radio), batarya, GCS bağlantısı, EKF veya geofence nedeniyle tetiklenir ve aracı RTL/LAND gibi güvenli bir moda alır. Log'daki ERR mesajlarının alt sistem kodları nedeni gösterir (ör. Subsys 5 radio, 6 batarya, 16 EKF). PX4'ün "RETURN ADVISED" veya "LANDING ADVISED" mesajları yalnızca uyarıdır; COM_LOW_BAT_ACT eylemi açılmadıkça araç kendiliğinden dönmez veya inmez.

## Çarpışma ve itki kaybı (EVT_CRASH EVT_THRUST_LOSS)
ArduPilot çarpışma kontrolü, araç belirli süre kontrolsüz kaldığında motorları durdurur ve CRASH_CHECK hatası kaydeder. 'Potential Thrust Loss' mesajı bir motorun maksimuma dayandığını ve itki kaybı olabileceğini gösterir.

## Otopilot hata kayıtları ve mesajları (EVT_ERROR EVT_NOTABLE_MESSAGES)
ArduPilot'un ERR kaydı bir alt sistem numarası ve hata kodu taşır; çoğu alt sistemde kod 0 hatanın düzeldiğini gösterir. Açılışta veya inişten sonra yazılan hatalar uçuşu etkilemez. Uçuş boyunca düzelmeyen hata ilgili donanımın (pusula, barometre, GPS, SD kart) veya ayarının kontrol edilmesi gerektiğini gösterir. PX4'ün parametre, mavlink, logger ve navigator modüllerinin yazdığı hatalar yazılım kaydıdır; aracın sağlığını göstermez. Önemli metin mesajları (EKF, GPS, failsafe) olayların sırasını anlamaya yarar.

## Log kesilmesi (EVT_LOG_TRUNCATED EVT_FILE_TRUNCATED)
Araç arm'lı iken log bitiyorsa güç kesintisi, kart çökmesi veya SD kart sorunu olabilir. SD kartı değiştirmek ve güç beslemesini kontrol etmek önerilir.
