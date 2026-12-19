# Siber güvenlik analizi

## GPS aldatma (spoofing) belirtileri (SEC_GPS_IMU_MISMATCH SEC_GPS_DRIFT SEC_GPS_BARO_MISMATCH)
GPS aldatmada sahte uydu sinyalleri aracın konumunu yavaşça kaydırır. Belirtiler: GPS'in gösterdiği hareketin IMU ivmeleriyle açıklanamaması, araç hover modunda ve kumanda merkezdeyken GPS konumunun sürekli kayması, GPS irtifası ile barometre irtifasının ayrışması, uydu sayısında ani sıçrama ve GPS zamanında atlama. Bunların hiçbiri tek başına kesin kanıt değildir; çok yollu yansıma ve parazit de benzer belirtiler verebilir.

## İmkânsız hareket ve zaman atlaması (SEC_IMPOSSIBLE_MOTION SEC_GPS_TIME_JUMP SEC_SAT_JUMP)
Aracın fiziksel olarak yapamayacağı ivme veya hız, GPS saatinde geriye/ileriye atlama ve uydu sayısında ani artış sinyalin değiştiğinin işareti olabilir.

## Komut ve mod denetimi (SEC_PARAM_CHANGE_INFLIGHT SEC_MISSION_CHANGED SEC_MODE_NO_RC SEC_RETURN_NO_FAILSAFE SEC_MULTIPLE_COMMAND_SOURCES SEC_UNEXPECTED_DISARM)
Uçuş sırasında parametre değişikliği (özellikle failsafe, geofence, arming parametreleri), görev değişikliği, kumandadan gelmeyen mod değişiklikleri ve beklenmeyen disarm, yetkisiz bir yer istasyonunun bağlandığına işaret edebilir. MAVLink 2 imzalama (signing) ve şifreli telemetri bağlantısı bu riski azaltır. Bu bulgular yetkili operatör eylemleriyle de açıklanabilir; uçuş kayıtlarıyla karşılaştırın.
