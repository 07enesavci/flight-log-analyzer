"""Sürü (çoklu İHA) demo logları: aynı görevi ofsetli uçan araçlar."""

from __future__ import annotations

from pathlib import Path

from fla.sim.flight import Fault, SimConfig, simulate, write_bin


def swarm_configs(seed: int = 0, close_pair: bool = True, weak_vehicle: bool = True) -> list[SimConfig]:
    """3 araç: iha1 (40 m güney, 2 sn geç başlar), iha2 (8 m doğu), iha3 (iha2'nin 2 m doğusu → ayrılma ihlali)."""
    base = {"mission": "square", "seed": seed}
    cfgs = [
        SimConfig(**base, sysid=1, offset_n=-40.0, gps_start_ms=216_002_000),  # type: ignore[arg-type]
        SimConfig(**base, sysid=2, offset_e=8.0),  # type: ignore[arg-type]
        SimConfig(**base, sysid=3, offset_e=10.0 if close_pair else 16.0,  # type: ignore[arg-type]
                  faults=[Fault("motor_weak", magnitude=0.7, params={"motor": 2})] if weak_vehicle else []),
    ]
    for i, c in enumerate(cfgs):
        c.seed = seed * 10 + i
    return cfgs


def generate_swarm(directory: str | Path, seed: int = 0, close_pair: bool = True) -> list[Path]:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for c in swarm_configs(seed, close_pair):
        p = d / f"iha{c.sysid}.bin"
        write_bin(simulate(c), str(p))
        paths.append(p)
    return paths
