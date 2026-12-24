"""Senaryo regresyon testleri: her etiketli arıza doğru teşhis edilmeli, yanlış alarm olmamalı."""

from __future__ import annotations

import re

import numpy as np
import pytest

from fla.sim.scenarios import SCENARIOS

NAMES = [s.name for s in SCENARIOS]


def _check(result, sc, fmt: str = "bin") -> None:  # type: ignore[no-untyped-def]
    expected = sc.expected if fmt == "bin" else sc.expected - sc.ardupilot_only
    all_codes = {f.code for f in result.findings}
    alarm = {f.code for f in result.findings if f.severity.value != "info" or f.category == "security"}
    sec = {f.code for f in result.security_findings}
    missing = (expected - all_codes) | (sc.expected_security - sec)
    assert not missing, f"{sc.name}: beklenen bulgu yok: {sorted(missing)} (bulunan: {sorted(all_codes)})"
    forbidden = sc.forbidden & alarm
    assert not forbidden, f"{sc.name}: yanlış alarm: {sorted(forbidden)}"
    for f in result.findings:
        assert f.title and f.description and f.recommendation, f"{f.code}: boş metin"


@pytest.mark.parametrize("name", NAMES)
def test_scenario_bin(name, analyzed, scenario_map) -> None:  # type: ignore[no-untyped-def]
    _check(analyzed(name, "bin"), scenario_map[name])


@pytest.mark.parametrize("name", NAMES)
def test_scenario_ulg(name, analyzed, scenario_map) -> None:  # type: ignore[no-untyped-def]
    _check(analyzed(name, "ulg"), scenario_map[name], "ulg")


@pytest.mark.parametrize("name", ["normal_hover", "normal_mission"])
@pytest.mark.parametrize("fmt", ["bin", "ulg"])
def test_normal_flights_are_clean(name, fmt, analyzed) -> None:  # type: ignore[no-untyped-def]
    r = analyzed(name, fmt)
    assert r.score == 100
    assert r.score_label == "İyi"
    assert not [f for f in r.findings if f.severity.value != "info"]
    assert r.security["risk_level"] == "Düşük"


def test_no_analyzer_errors(analyzed) -> None:  # type: ignore[no-untyped-def]
    for s in SCENARIOS:
        for fmt in ("bin", "ulg"):
            r = analyzed(s.name, fmt)
            errors = {k: v for k, v in r.analyzers_skipped.items() if v.startswith("hata")}
            assert not errors, f"{s.name}/{fmt}: {errors}"


def test_computed_numbers_have_no_fixed_suffix(analyzed) -> None:  # type: ignore[no-untyped-def]
    """Türkçe ek sayıya göre değişir (%5'i, %6'sı, %40'ı); hesaplanan sayıya sabit ek yazılamaz.

    Metinde hep aynı yazılan yüzdelik adları (%95'lik, %99'luk) hesaplanan sayı değildir.
    """
    from fla.narrative import build_narrative

    for s in SCENARIOS:
        r = analyzed(s.name)
        n = build_narrative(r)
        for text in [*(f.description for f in r.findings), n["general"], n["security"]]:
            assert not re.search(r"%\d+(\.\d+)?'(?!lik |luk )", text), f"{s.name}: {text}"


@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 2])
def test_other_seeds(seed, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from fla.pipeline import analyze_path

    for sc in SCENARIOS:
        r = analyze_path(str(sc.write(tmp_path, seed=seed)), use_cache=False)
        _check(r, sc)


def test_simulated_hover_shakes_no_more_than_a_real_one(analyzed) -> None:  # type: ignore[no-untyped-def]
    """Gerçek normal uçuşlarda (30 PX4, 6 ArduPilot) tutum titreşimi ~1.5 Hz ve 10 °/s'nin altındadır.

    Her örnekte bağımsız açı gürültüsü ±23 °/s'lik sahte bir salınım üretir.
    """
    log = analyzed("normal_hover", "bin").log
    imu, att = log.imu.loc[20:60], log.attitude.loc[20:60]
    for gyr, axis in (("gyr_x", "roll"), ("gyr_y", "pitch")):
        rate, angle = np.degrees(imu[gyr].std()), att[axis].std()
        assert rate < 6.0
        assert 0.5 < rate / (2 * np.pi * angle) < 3.0  # Hz
