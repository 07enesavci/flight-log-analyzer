# flight-log-analyzer

**İHA uçuş loglarını (ArduPilot `.bin/.log`, PX4 `.ulg`) otomatik analiz eden, sorunları Türkçe açıklayan ve ne yapmanız gerektiğini söyleyen açık kaynak araç.**

![Demo](img/demo.gif)

## Neler yapar?

- **Sağlık skoru** ve önem sırasına dizilmiş **bulgular**: titreşim (FFT dahil), batarya, motorlar, GPS, pusula, tutum/PID, sensör arızaları, EKF, güç, failsafe/crash.
- Her bulgu için **ne bulundu** (sayılarla) ve **ne yapmalı** (somut adımlar, parametre adları).
- **Güvenlik değerlendirmesi**: GPS aldatma belirtileri, uçuşta parametre/görev değişikliği, kumandasız mod değişikliği.
- **ML anomali tespiti** (Isolation Forest, autoencoder, LSTM) ve isteğe bağlı **yerel LLM özeti**.
- **Sürü analizi**, **öncesi/sonrası karşılaştırma**, etkileşimli **HTML/PDF raporlar**, **web arayüzü** ve **REST API**.

## Hızlı başlangıç

```bash
git clone https://github.com/07enesavci/flight-log-analyzer.git && cd flight-log-analyzer
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[all]"
fla demo                      # örnek loglar üretir ve analiz eder
fla analyze ucus.bin --open   # kendi logunuz
```

Devamı: [Kurulum](kurulum.md) · [Kullanım](kullanim.md) · [Analizler](analizler.md) · [Katkı](katki.md)

| HTML rapor | Filo raporu |
|---|---|
| ![HTML](img/html_rapor.png) | ![Filo](img/filo_raporu.png) |

!!! warning "Karar destek aracıdır"
    Bulgular uçuş güvenliği için bir uzmanın değerlendirmesinin yerini tutmaz. Güvenlik bulguları saldırı **kanıtı değil**, inceleme gerektiren belirtilerdir.
