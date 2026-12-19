"""Etiketli arıza veri seti dışa aktarımı (makale ve ML deneyleri için).

Her senaryo ve tohum için bir log ile birlikte ``labels.json`` yazılır. Bu dosya
arıza aralıklarını (log zamanı, saniye), beklenen bulgu kodlarını ve simülasyon
ayarlarını içerir; böylece veri seti başka araçlarla da kullanılabilir.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fla import __version__
from fla.sim.flight import simulate, write_bin
from fla.sim.scenarios import SCENARIOS, Scenario, get_scenario

DATASET_FORMAT = 1


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 3)
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


def export_dataset(
    directory: str | Path,
    seeds: Iterable[int] = (0,),
    names: Iterable[str] | None = None,
    px4: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Senaryoları üretip ``directory`` altına yazar ve manifest sözlüğünü döndürür.

    Klasör yapısı: ``<dir>/<senaryo>/seed<N>.bin`` (+ ``.ulg``) ve ``<dir>/labels.json``.
    """
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    scenarios: list[Scenario] = [get_scenario(n) for n in names] if names else list(SCENARIOS)
    entries: list[dict[str, Any]] = []
    for sc in scenarios:
        sub = root / f"{sc.id:02d}_{sc.name}"
        sub.mkdir(exist_ok=True)
        for seed in seeds:
            cfg = sc.config(seed)
            sim = simulate(cfg)
            files = []
            p = sub / f"seed{seed}.bin"
            write_bin(sim, str(p))
            files.append(p.relative_to(root).as_posix())
            if px4:
                from fla.sim.ulog_writer import write_ulg

                q = sub / f"seed{seed}.ulg"
                write_ulg(sim, str(q))
                files.append(q.relative_to(root).as_posix())
            entries.append(
                {
                    "scenario": sc.name,
                    "scenario_id": sc.id,
                    "title": sc.title_tr,
                    "seed": seed,
                    "files": files,
                    "normal": not sc.expected and not sc.expected_security,
                    "expected_codes": sorted(sc.expected),
                    "expected_security_codes": sorted(sc.expected_security),
                    "forbidden_codes": sorted(sc.forbidden),
                    "faults": [
                        {
                            "kind": lb["kind"],
                            "t_start": round(float(lb["t_start"]), 2),
                            "t_end": round(float(lb["t_end"]), 2),
                        }
                        for lb in sim.labels
                    ],
                    "injected": [_jsonable(asdict(f)) for f in cfg.faults],
                    "duration_s": round(float(sim.end_time), 1),
                    "truncated": bool(sim.truncated),
                }
            )
            if progress:
                progress(f"{sc.name} seed{seed}")
    manifest = {
        "format": DATASET_FORMAT,
        "generator": f"flight-log-analyzer {__version__}",
        "time_unit": "s (log zamanı, TimeUS/1e6)",
        "n_logs": len(entries),
        "entries": entries,
    }
    (root / "labels.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
