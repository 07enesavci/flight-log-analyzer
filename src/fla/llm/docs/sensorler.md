# Sensör arızaları

## IMU arızası (SENSOR_ACCEL_FAIL SENSOR_GYRO_FAIL)
Otopilot tutumu jiroskoptan, hızı ve titreşimi ivmeölçerden hesaplar. Uçuşta sağlıksız işaretlenen veya hep aynı değeri veren (donmuş) IMU, yedeği olsa bile kart, lehim, ısı veya titreşim sorununu gösterir; yedeği yoksa kontrol kaybına yol açar. ArduPilot IMU mesajındaki AH ve GH alanları, PX4 sensors_status_imu konusu bu bayrakları taşır. Kartı değiştirmeden uçmayın; önce aşırı titreşimi, kart montajını ve beslemeyi kontrol edin, kalibrasyonu yenileyin.

## Barometre arızası (SENSOR_BARO_FAIL)
Barometre bozulunca otopilot varsa yedek barometreye geçer; yedek yoksa irtifa GPS ve ivmeölçerden hesaplanır ve metrelerce kayabilir. Nem, toz, ışık alan sensör, gevşek I2C kablosu ve kutu içindeki basınç değişimi sık görülen nedenlerdir. ArduPilot bu durumu ayrıca ERR alt sistem 18, kod 4 ile kaydeder.

## Pusula arızası (SENSOR_MAG_FAIL)
Uçuşta sağlıksız işaretlenen pusula veri göndermeyi kesmiştir: en sık neden GPS direğine giden uzun, gevşek veya kırık I2C kablosudur. Bu, manyetik parazitten farklı bir sorundur; parazitte veri gelir ama yanlıştır (MAG_CURRENT_CORRELATION). Tek pusula varsa yön yalnızca jiroskop ve GPS'ten tahmin edilir, konum tutma bozulabilir. Kabloyu ve konnektörü onarın; kullanılmayan pusulayı kapatın (ArduPilot COMPASS_USE2 veya COMPASS_USE3 = 0, PX4 CAL_MAGx_PRIO = 0). ArduPilot birincil pusula bozulunca ayrıca ERR alt sistem 3, kod 4 yazar.
