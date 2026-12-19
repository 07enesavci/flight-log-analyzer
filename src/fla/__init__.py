"""flight-log-analyzer (fla): İHA uçuş loglarını otomatik analiz eden araç.

Hızlı kullanım::

    from fla import analyze_file
    result = analyze_file("ucus.bin")
    print(result.score, [f.code for f in result.findings])
"""

from __future__ import annotations

__version__ = "0.4.0"

from fla.models import AnalysisResult, Finding, FlightLog, Severity

__all__ = ["AnalysisResult", "Finding", "FlightLog", "Severity", "__version__", "analyze_file", "load_log"]


def load_log(path: str, use_cache: bool = True):  # type: ignore[no-untyped-def]
    """Bir log dosyasını (.bin / .ulg) okuyup :class:`FlightLog` döndürür."""
    from fla.parsers import load_log as _load

    return _load(path, use_cache=use_cache)


def analyze_file(path: str, config_path: str | None = None, use_cache: bool = True, ml: bool = False):  # type: ignore[no-untyped-def]
    """Log dosyasını okuyup tüm analizleri çalıştırır ve :class:`AnalysisResult` döndürür."""
    from fla.pipeline import analyze_path

    return analyze_path(path, config_path=config_path, use_cache=use_cache, ml=ml)
