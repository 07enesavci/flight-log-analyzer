"""BaseAnalyzer ve analiz modülü kayıt defteri (registry)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from fla.models import Finding, FlightLog, Severity

REGISTRY: dict[str, type[BaseAnalyzer]] = {}


class BaseAnalyzer(ABC):
    """Tüm analiz modüllerinin temel sınıfı.

    Alt sınıflar ``name``, ``required`` ve ``analyze`` tanımlar. Sınıf tanımlandığı anda
    otomatik olarak :data:`REGISTRY`'ye eklenir: yeni kontrol = yeni dosya.
    """

    name: ClassVar[str] = ""
    title_tr: ClassVar[str] = ""
    required: ClassVar[list[str]] = []
    category: ClassVar[str] = "health"  # "health" | "security"
    order: ClassVar[int] = 100
    # Modülün anlamlı olduğu araç tipleri (None: hepsi). "unknown" tipli loglarda her modül çalışır.
    vehicles: ClassVar[frozenset[str] | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.name and not getattr(cls, "__abstractmethods__", None):
            REGISTRY[cls.name] = cls

    def vehicle_ok(self, log: FlightLog) -> bool:
        return self.vehicles is None or log.vehicle_type in self.vehicles or log.vehicle_type == "unknown"

    def can_run(self, log: FlightLog) -> bool:
        return all(log.table(r) is not None for r in self.required)

    def missing(self, log: FlightLog) -> list[str]:
        return [r for r in self.required if log.table(r) is None]

    @abstractmethod
    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]: ...

    # ------------------------------------------------------------------ yardımcı
    def finding(
        self,
        code: str,
        severity: Severity,
        title: str,
        description: str,
        recommendation: str,
        t_start: float | None = None,
        t_end: float | None = None,
        metrics: dict[str, Any] | None = None,
        plot_hint: list[str] | None = None,
        context_s: float = 0.0,
    ) -> Finding:
        return Finding(
            analyzer=self.name,
            code=code,
            severity=severity,
            title=title,
            description=description,
            recommendation=recommendation,
            t_start=None if t_start is None else max(0.0, t_start),
            t_end=t_end,
            metrics=metrics or {},
            plot_hint=plot_hint or [],
            category=self.category,
            context_s=context_s,
        )

    @staticmethod
    def section(cfg: dict[str, Any], name: str) -> dict[str, Any]:
        v = cfg.get(name, {})
        return v if isinstance(v, dict) else {}
