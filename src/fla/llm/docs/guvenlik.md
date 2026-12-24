# Siber güvenlik analizi

## GPS aldatma (spoofing) belirtileri (SEC_GPS_IMU_MISMATCH SEC_GPS_DRIFT SEC_GPS_POS_VEL_DRIFT SEC_GPS_BARO_MISMATCH)
GPS aldatmada sahte uydu sinyalleri aracın konumunu yavaşça kaydırır. Belirtiler: GPS'in gösterdiği hareketin IMU ivmeleriyle açıklanamaması, araç hover modunda ve kumanda merkezdeyken GPS konumunun sürekli kayması, GPS konumunun alıcının kendi bildirdiği hızdan ayrışması (otopilot konumu sabit tutarken araç gerçekte ters yöne sürüklenir), GPS irtifası ile barometre irtifasının ayrışması, uydu sayısında ani sıçrama ve GPS zamanında atlama. Bunların hiçbiri tek başına kesin kanıt değildir; çok yollu yansıma ve parazit de benzer belirtiler verebilir.

## İmkânsız hareket ve zaman atlaması (SEC_IMPOSSIBLE_MOTION SEC_GPS_TIME_JUMP SEC_SAT_JUMP)
Aracın fiziksel olarak yapamayacağı ivme veya hız, GPS saatinde geriye/ileriye atlama ve uydu sayısında ani artış sinyalin değiştiğinin işareti olabilir.

## Komut ve mod denetimi (SEC_PARAM_CHANGE_INFLIGHT SEC_MISSION_CHANGED SEC_MODE_NO_RC SEC_MODE_REASON_MISMATCH SEC_RETURN_NO_FAILSAFE SEC_MULTIPLE_COMMAND_SOURCES SEC_UNEXPECTED_DISARM)
Uçuş sırasında parametre değişikliği (özellikle failsafe, geofence, arming parametreleri), görev değişikliği, kumandadan gelmeyen mod değişiklikleri ve beklenmeyen disarm, yetkisiz bir yer istasyonunun bağlandığına işaret edebilir. MAVLink 2 imzalama (signing) ve şifreli telemetri bağlantısı bu riski azaltır. PX4 loglarında her komutun dışarıdan mı geldiği ve kaynağın sistem/bileşen kimliği kayıtlıdır (vehicle_command); QGroundControl genellikle 255/190'dır. Bu bulgular yetkili operatör eylemleriyle de açıklanabilir; uçuş kayıtlarıyla karşılaştırın.

## MAVLink imzalama ve bağlantı ayarı (SEC_SIGNING_OFF SEC_MAVLINK1_LINK)
MAVLink varsayılan olarak ne şifrelidir ne de imzalıdır; telsiz bağlantısına erişen biri araca komut gönderebilir. MAVLink2 imzalamada araç ile yer istasyonu ortak bir anahtar kullanır ve araç imzasız komutları reddeder; veri yine şifrelenmez. MAVLink1 paketleri imzalanamaz. ArduPilot'ta telemetri portunu MAVLink2'ye alın (SERIALn_PROTOCOL=2) ve anahtarı Mission Planner'da SETUP → Advanced → MAVLink Signing ekranından kurun. PX4'te imzalama 1.18 sürümüyle gelmiştir; anahtar yer istasyonundan yüklenir ve SD kartta saklanır.

## Telemetri kaydı denetimi (SEC_TLOG_UNSIGNED SEC_TLOG_MIXED_SIGNING SEC_TLOG_MAVLINK1 SEC_TLOG_UNKNOWN_SOURCE SEC_TLOG_MULTIPLE_GCS SEC_TLOG_CRITICAL_CMD SEC_TLOG_PARAM_SET SEC_TLOG_EMPTY)
Paketlerin imzalı olup olmadığı uçuş logunda görünmez; yer istasyonunun .tlog kaydı 'fla tlog' ile denetlenir. Denetim imzalı ve imzasız paketlerin oranını, komut gönderen sistem kimliklerini, uçuş sırasındaki kritik komutları ve parametre değişikliklerini listeler. Tanınmayan bir kaynaktan gelen komut veya imzalı akıştaki imzasız komut en ciddi belirtidir. İmzanın doğruluğu denetlenmez, bunun için anahtar gerekir.
