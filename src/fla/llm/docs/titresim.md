# Titreşim

## Titreşim seviyeleri ve eşikler (VIB_HIGH_X VIB_HIGH_Y VIB_HIGH_Z)
ArduPilot VIBE mesajı her eksende ivmeölçerin yüksek frekanslı bileşeninin standart sapmasını m/s² cinsinden kaydeder. Genel kabul: 30 m/s² altı iyi, 30-60 arası sınırda, 60 üstü tehlikeli. Yüksek titreşim EKF'in ivmeölçer verisine güvenini azaltır; irtifa ve konum tutma bozulur, aşırı durumda araç tırmanarak kontrolden çıkabilir (Z ekseni özellikle önemlidir). PX4'te titreşim, ham ivmeölçerin 5 Hz üstü bileşeninin RMS değeri olarak yaklaşık hesaplanır; bu değer için uyarı sınırı 10, kritik sınır 20 m/s²'dir. Flight Review'daki 'accel_vibration_metric' ayrı bir ölçüdür (PX4 1.13 ve sonrası): 4,9 m/s² altı iyi, 9,8 m/s² üstü kötüdür.

## Clipping (VIB_CLIPPING)
Clip sayacı, ivmeölçerin ölçüm sınırına (genellikle ±16 g) ulaştığı örnek sayısıdır. Uçuş boyunca artmamalıdır. Artıyorsa ivme verisi kesilmiş (doygun) demektir ve konum/irtifa kestirimi güvenilmezdir. Çözüm: titreşim kaynağını gidermek (pervane balansı, motor yatakları), kartı sönümleyici montaja almak.

## Baskın frekans ve harmonik notch filtresi (VIB_FFT_PEAK)
Titreşim spektrumundaki baskın tepe genellikle motor/pervane dönüş frekansı veya harmoniğidir. ArduPilot'ta INS_HNTCH_ENABLE=1, INS_HNTCH_FREQ (hover frekansı), INS_HNTCH_BW (genellikle frekansın yarısı), INS_HNTCH_MODE=1 (gaz tabanlı) veya ESC telemetrisi varsa 3 ile harmonik notch filtresi ayarlanır. PX4'te IMU_GYRO_DNF_EN (dinamik notch, ESC RPM) veya IMU_GYRO_NF0_FRQ statik notch kullanılır.

## Z ekseni baskın titreşim (VIB_Z_DOMINANT)
Z ekseni titreşiminin X/Y'den belirgin yüksek olması genellikle pervane dengesizliği, eğik pervane veya kartın gövdeye sert montajından kaynaklanır. Önce pervaneleri değiştirip balans yapın, sonra kart montajını yumuşatın.
