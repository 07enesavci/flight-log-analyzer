# Batarya ve güç tüketimi

## Hücre voltajı (BAT_LOW_CELL)
LiPo hücre voltajı yük altında 3.5 V altına inmemelidir; 3.3 V altı hücreye kalıcı hasar verebilir ve ani güç kaybı riski taşır. Li-ion hücreler daha düşük voltaja (≈3.0 V) dayanır; bunun için 'liion' profili kullanılır. ArduPilot'ta BATT_LOW_VOLT, BATT_CRT_VOLT ve BATT_FS_LOW_ACT; PX4'te BAT_LOW_THR, BAT_CRIT_THR ve COM_LOW_BAT_ACT parametreleri failsafe davranışını belirler.

## Voltaj düşmesi / iç direnç (BAT_SAG)
Gaz artışında voltajın orantısız düşmesi bataryanın iç direncinin yüksek olduğunu gösterir. Eski, şişmiş veya soğuk batarya ya da düşük C değerli batarya buna yol açar. İç direnç = ΔV / ΔI. Hücre başına 10 mΩ altı iyi, 20 mΩ üstü yaşlanma işaretidir.

## Akım sensörü yok (BAT_NO_CURRENT)
Akım verisi sıfır veya sabitse güç modülü yanlış yapılandırılmıştır (ArduPilot: BATT_MONITOR, BATT_AMP_PERVLT; PX4: BAT1_A_PER_V). Akım ölçülmeden tüketilen mAh ve kalan süre tahmin edilemez; batarya failsafe'i yalnızca voltaja dayanır.

## Tüketim ve dayanıklılık (BAT_CONSUMPTION)
Ortalama akım ve tüketilen mAh'ten, kapasitenin %80'i kullanılacak şekilde tahmini uçuş süresi hesaplanır. Bataryayı %20'nin altına boşaltmamak ömrünü uzatır.

## Sıcaklık (BAT_HOT)
Batarya sıcaklığı 60 °C üstüne çıkmamalıdır. Yüksek sıcaklık aşırı akım, yetersiz C değeri veya yaşlanmış hücreye işaret eder.
