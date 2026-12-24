# GPS ve EKF

## GPS fix kaybı (GPS_FIX_LOST)
3D fix kaybında konum tabanlı modlar (Loiter, PosHold, Auto, RTL) çalışamaz; ArduPilot EKF failsafe ile LAND/AltHold moduna geçer. Nedenler: anten görüşünün engellenmesi, elektromanyetik parazit (özellikle USB 3, video verici), kablo/bağlantı sorunu. GPS'i gövdenin üstüne, güç kablolarından uzağa yerleştirin.

## Uçuş boyunca fix yok (GPS_NO_FIX)
GPS bağlıdır ama uçuş boyunca hiç 3D fix alınamamıştır. Kapalı alanda bu beklenen bir durumdur. Açık alanda antenin gökyüzünü gördüğünü, anten kablosunu ve yakındaki parazit kaynaklarını (USB 3, video verici) kontrol edin. Fix olmadan Loiter, Auto ve RTL gibi konum tutan modlar kullanılamaz.

## Uydu sayısı ve HDOP (GPS_LOW_SATS GPS_HIGH_HDOP)
Güvenli konum tutma için en az 6 (tercihen 10+) uydu ve 1.5 altı HDOP önerilir. HDOP 2 üstü konum hatasının arttığını gösterir. Kalkıştan önce GPS'in 'HDOP < 1.5' ve yeterli uydu ile oturmasını bekleyin.

## GPS sıçraması / glitch (GPS_JUMP)
Ardışık iki GPS noktası arasındaki mesafe fiziksel olarak imkânsız bir hız gerektiriyorsa (ör. 50 m/s üstü) GPS glitch vardır. Çok yollu yansıma (binalar arası), parazit veya kasıtlı karıştırma/aldatma neden olabilir. ArduPilot GPS glitch algılarsa EKF GPS'i geçici olarak reddeder.

## EKF inovasyon oranları (EKF_INNOVATION_HIGH EKF_RATIO_ELEVATED)
EKF test oranları (SV hız, SP konum, SH irtifa, SM pusula) sensör ölçümünün EKF tahmininden ne kadar saptığını gösterir. 0.5 altı normal, 0.8 üstü uyarı, 1.0 üstü ölçüm reddedilir. Sürekli yüksek SM pusula sorununu, yüksek SV/SP GPS sorununu, yüksek SH baro/titreşim sorununu gösterir.

## EKF lane değişimi (EKF_LANE_SWITCH)
Birden fazla IMU varsa EKF3 her IMU için ayrı 'lane' çalıştırır ve sorunlu lane'den sağlıklı olana geçer. Sık lane değişimi IMU'lardan birinde titreşim, ısı veya kalibrasyon sorunu olduğunu gösterir.
