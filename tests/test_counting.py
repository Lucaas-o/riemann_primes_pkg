"""Pruebas de conteo exacto pi(N), consistencia entre métodos y propiedades."""

import math
import pytest

from riemann_primes.config import ComputeConfig
from riemann_primes.counting import (
    KNOWN_PI_VALUES,
    count_pi,
    count_pi_lucy,
    count_pi_meissel_lehmer,
    nth_prime,
)
from riemann_primes.exceptions import DomainError
from riemann_primes.sieves import run_sieve


@pytest.mark.parametrize("limit", [10, 100, 1_000, 10_000, 100_000, 1_000_000])
def test_cross_check_sieve_lucy_lehmer(
    limit: int, fast_compute_config: ComputeConfig
) -> None:
    """Comprueba coincidencia exacta entre criba, Lucy-Hedgehog y Meissel-Lehmer."""
    sieve_cnt = run_sieve(limit, mode="count", config=fast_compute_config)[0].count
    lucy_cnt = count_pi_lucy(limit, fast_compute_config).pi_value
    lehmer_cnt = count_pi_meissel_lehmer(limit, fast_compute_config).pi_value
    expected = KNOWN_PI_VALUES[limit]
    assert sieve_cnt == expected
    assert lucy_cnt == expected
    assert lehmer_cnt == expected


def test_counting_edge_cases_and_properties(fast_compute_config: ComputeConfig) -> None:
    """Verifica monotonía, densidad asintótica y cota superior razonable."""
    xs = [2, 3, 10, 50, 250, 1_000, 10_000, 50_000]
    vals = [count_pi(x, method="auto", config=fast_compute_config).pi_value for x in xs]
    assert all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))
    for x, pi_x in zip(xs, vals):
        if x >= 100:
            pnt_bound = (x / math.log(x)) * 1.3
            assert pi_x <= pnt_bound


def test_nth_prime_basic(fast_compute_config: ComputeConfig) -> None:
    """Verifica nth_prime en índices pequeños y casos límite."""
    assert nth_prime(1, fast_compute_config) == 2
    assert nth_prime(2, fast_compute_config) == 3
    assert nth_prime(3, fast_compute_config) == 5
    assert nth_prime(25, fast_compute_config) == 97
    with pytest.raises(DomainError):
        nth_prime(0, fast_compute_config)


@pytest.mark.parametrize("limit", [123_456, 350_000, 2_500_000])
def test_cross_check_non_cached_limit(
    limit: int, fast_compute_config: ComputeConfig
) -> None:
    """Verifica Meissel-Lehmer frente a Lucy y criba en límites fuera de KNOWN_PI_VALUES."""
    sieve_cnt = run_sieve(limit, mode="count", config=fast_compute_config)[0].count
    lucy_cnt = count_pi_lucy(limit, fast_compute_config).pi_value
    lehmer_cnt = count_pi_meissel_lehmer(limit, fast_compute_config).pi_value
    assert sieve_cnt == lucy_cnt == lehmer_cnt


@pytest.mark.slow
def test_pi_1e9_two_methods(fast_compute_config: ComputeConfig) -> None:
    """Prueba lenta: verifica pi(10^9) = 50847534 con dos métodos independientes."""
    n = 1_000_000_000
    r_lehmer = count_pi_meissel_lehmer(n, fast_compute_config)
    r_sieve = run_sieve(n, mode="count", config=fast_compute_config)[0]
    assert r_lehmer.pi_value == KNOWN_PI_VALUES[n]
    assert r_sieve.count == KNOWN_PI_VALUES[n]