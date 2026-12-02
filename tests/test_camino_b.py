"""Pruebas para Camino B: función Z(t) de Riemann-Siegel, brechas y carrera de primos."""

import pytest

from riemann_primes.cli import main
from riemann_primes.config import ComputeConfig
from riemann_primes.exceptions import DomainError
from riemann_primes.prime_analysis import analyze_prime_gaps, chebyshev_prime_race
from riemann_primes.riemann_siegel import (
    find_zeros_by_sign_change,
    riemann_siegel_Z,
    riemann_siegel_Z_fast,
)


def test_riemann_siegel_z_and_zeros() -> None:
    """Verifica que Z(t) sea real, anule los primeros ceros y los localice por cambio de signo."""
    t1 = 14.1347251417
    assert abs(riemann_siegel_Z(t1, dps=25, fast=False)) < 1e-8
    assert abs(riemann_siegel_Z_fast(t1)) < 1e-3

    zeros = find_zeros_by_sign_change(10.0, 32.0, step=0.25, tol=1e-7, fast=False, dps=25)
    assert len(zeros) == 4
    expected = [14.134725, 21.022040, 25.010858, 30.424876]
    for z, exp_t in zip(zeros, expected):
        assert abs(z.t - exp_t) < 1e-5

    zeros_fast = find_zeros_by_sign_change(10.0, 32.0, step=0.25, tol=1e-7, fast=True)
    assert len(zeros_fast) == 4
    for z, exp_t in zip(zeros_fast, expected):
        assert abs(z.t - exp_t) < 1e-3

    # Verifica el régimen asintótico rápido (t >= 50) frente a mpmath.
    assert abs(riemann_siegel_Z_fast(1000.0) - riemann_siegel_Z(1000.0, dps=25, fast=False)) < 1e-3

    with pytest.raises(DomainError):
        find_zeros_by_sign_change(20.0, 10.0)


def test_prime_gaps_and_chebyshev_race(fast_compute_config: ComputeConfig) -> None:
    """Verifica brechas entre primos y el primer adelantamiento en x=26861 de Chebyshev."""
    gaps = analyze_prime_gaps(1000, config=fast_compute_config)
    assert gaps.prime_count == 168
    assert gaps.max_gap == 20
    assert gaps.max_gap_pair == (887, 907)
    assert gaps.twin_primes == 35
    assert 0.0 < gaps.records[-1].cramer_ratio < 1.0

    race = chebyshev_prime_race(30_000, config=fast_compute_config)
    assert race.r2_lead_fraction > 0.95
    assert race.first_r1_lead_x == 26_861


def test_cli_camino_b_subcommands(capsys) -> None:
    """Verifica los subcomandos CLI `siegel`, `gaps` y `race`."""
    assert main(["siegel", "--t-min", "10", "--t-max", "26", "--step", "0.25", "--quiet"]) == 0
    out_s = capsys.readouterr().out
    assert "Ceros detectados" in out_s and "14.134" in out_s

    assert main(["gaps", "--limit", "1000", "--quiet", "--no-progress"]) == 0
    out_g = capsys.readouterr().out
    assert "brecha_max=20" in out_g

    assert main(["race", "--limit", "30000", "--quiet", "--no-progress"]) == 0
    out_r = capsys.readouterr().out
    assert "26861" in out_r
