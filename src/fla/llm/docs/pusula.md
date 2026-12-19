# Pusula (manyetometre)

## Akım kaynaklı parazit (MAG_CURRENT_CORRELATION)
Manyetik alan şiddetinin motor akımıyla birlikte değişmesi, güç kablolarının veya ESC'lerin pusulayı etkilediğini gösterir. Alan şiddetindeki değişim %30'u aşarsa yön hatası ciddi olur ve 'toilet bowl' (dairesel salınım) görülebilir. Çözüm: pusulayı direk üzerine almak, batarya kablolarını bükümlü ve kısa yapmak, ArduPilot'ta CompassMot kalibrasyonu (COMPASS_MOTCT=2), PX4'te CAL_MAG_COMP_TYP ile akım kompanzasyonu.

## Alan şiddeti değişimi ve tutarsız pusulalar (MAG_FIELD_VARIATION MAG_INCONSISTENT)
Uçuş boyunca alan şiddeti sabit kalmalıdır. Pusulalar arası yön farkı 15-20 derecenin üstündeyse biri yanlış kalibre edilmiş veya yanlış yönlendirilmiş (COMPASS_ORIENT) olabilir. Yeniden kalibrasyon ve metal/manyetik nesnelerden uzak kalibrasyon yapın.

## Yön ile iz arasındaki fark (MAG_HEADING_TRACK_DIFF)
İleri uçuşta araç yönü ile GPS iz yönü arasındaki sürekli büyük fark (rüzgârla açıklanamayan) pusula hatasına işaret eder.
