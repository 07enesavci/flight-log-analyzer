# Katkı rehberi

Katkılarınız için teşekkürler! Hata bildirimi, yeni analiz modülü, eşik iyileştirmesi, dokümantasyon ve gerçek log örnekleri memnuniyetle karşılanır.

## Geliştirme ortamı

```bash
git clone <repo> && cd flight-log-analyzer
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[all,dev]"
pre-commit install
pytest                     # ~2 dakika; gerçek log gerekmez, senaryolar simülatörle üretilir
pytest -m "not slow"       # hızlı alt küme
ruff check . && ruff format . && mypy src
```

## Yeni analiz modülü eklemek

`src/fla/analyzers/` altına yeni bir dosya ekleyin. Kayıt otomatiktir:

```python
from typing import Any
from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import airborne_part, fmt_intervals, runs
from fla.models import Finding, FlightLog, Severity


class RangefinderAnalyzer(BaseAnalyzer):
    name = "rangefinder"
    title_tr = "Mesafe sensörü"
    required = ["ctun"]  # FlightLog tablo adları; yoksa modül atlanır

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        c = cfg.get("rangefinder", {})
        df = airborne_part(log.ctun, log, cfg)
        ...
        return [
            self.finding(
                "RNG_OUT_OF_RANGE",
                Severity.WARNING,
                "Mesafe sensörü menzil dışı",
                "Ne bulundu (sayısal değerlerle)...",
                "Ne yapmalı (somut adımlar, parametre adları)...",
                t_start=...,  # olayın kendi anı (s)
                t_end=...,
                context_s=0.0,  # olaydan önce incelenecek süre; grafikte birlikte vurgulanır
                metrics={...},
                plot_hint=["overview"],
            )
        ]
```

Kurallar:

* Bulgu metinleri **Türkçe**, sayısal ve eyleme dönük olmalı ("ne bulundu", "ne yapmalı").
* Eşikleri koda gömmeyin. `src/fla/data/thresholds.yaml` dosyasına kendi bölümünüzle ekleyin; kullanıcıların kopyaladığı `config/thresholds.yaml` bunun birebir aynısı olmalı.
* Yalnızca havada geçen süreyi değerlendirin (`airborne_part`). Gürültüye karşı minimum süre koşulu kullanın (`runs(..., min_duration=...)`).
* Kod adı `ALAN_NE` biçiminde, büyük harf olmalı.
* Her kod `docs/analizler.md` tablosunda bir satırla açıklanır.
* LLM bilgi notlarına (`src/fla/llm/docs/*.md`) kodunuzu içeren bir `## Başlık (KOD)` bölümü ekleyin.

Bu kuralların unutulanlarını testler bildirir.

## Test

* **Birim testi** (`tests/test_analyzers_unit.py`): sentetik `DataFrame` ile, log dosyası gerekmez.
* **Senaryo**: Arızayı `src/fla/sim/flight.py` simülatörüne ekleyin (`Fault("yeni_ariza")`). `src/fla/sim/scenarios.py` dosyasına beklenen ve yasaklı kodlarla bir senaryo ekleyin. Regresyon testi bunu hem `.bin` hem `.ulg` için otomatik doğrular.
* Kapsam %80'in altına düşmemeli.

## Gerçek loglar

Gerçek log paylaşırken kişisel konum bilgisine dikkat edin. Bir issue açıp "beklenen/gözlenen" bulguları yazmanız, eşiklerin gerçek verilerle kalibrasyonuna büyük katkıdır.

## Commit ve sürüm

* Conventional Commits: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`
* `main` her zaman çalışır durumda kalır. Özellikler `feat/...` dallarında geliştirilir.
* Sürümler semantik sürümlemeyle etiketlenir, değişiklikler `CHANGELOG.md` dosyasına yazılır.
