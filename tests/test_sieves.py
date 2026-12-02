"""Pruebas unitarias, cruzadas y de casos límite para cribas de primos."""

import importlib.util
from pathlib import Path
import pytest

from riemann_primes.config import ComputeConfig
from riemann_primes.counting import KNOWN_PI_VALUES
from riemann_primes.exceptions import ConfigurationError, DomainError
from riemann_primes.sieves import iter_primes, primes_in_range, run_sieve


@pytest.mark.parametrize(
    ("limit", "expected"),
    [
        (10, KNOWN_PI_VALUES[10]),
        (100, KNOWN_PI_VALUES[100]),
        (1_000, KNOWN_PI_VALUES[1_000]),
        (10_000, KNOWN_PI_VALUES[10_000]),
        (100_000, KNOWN_PI_VALUES[100_000]),
        (1_000_000, KNOWN_PI_VALUES[1_000_000]),
    ],
)
def test_sieve_known_pi_values(
    limit: int, expected: int, fast_compute_config: ComputeConfig
) -> None:
    """Verifica el conteo de la criba segmentada contra valores conocidos."""
    summary, _ = run_sieve(limit, mode="count", config=fast_compute_config)
    assert summary.count == expected


def test_iter_primes_and_range(fast_compute_config: ComputeConfig) -> None:
    """Verifica iterador y consulta por intervalo [low, high]."""
    assert list(iter_primes(1, fast_compute_config)) == []
    assert list(iter_primes(2, fast_compute_config)) == [2]
    assert list(iter_primes(3, fast_compute_config)) == [2, 3]
    assert primes_in_range(10, 30, fast_compute_config) == [11, 13, 17, 19, 23, 29]
    assert primes_in_range(30, 10, fast_compute_config) == []


def test_sieve_dump_mode(tmp_path: Path, fast_compute_config: ComputeConfig) -> None:
    """Verifica el volcado binario a disco en modo dump."""
    import numpy as np

    out_file = tmp_path / "primes_100.bin"
    summary, collected = run_sieve(100, mode="dump", out_path=out_file, config=fast_compute_config)
    assert collected is None
    assert summary.count == 25
    assert out_file.exists()
    loaded = np.fromfile(out_file, dtype=np.int64)
    assert loaded.size == 25
    assert loaded.tolist()[:5] == [2, 3, 5, 7, 11]


@pytest.mark.parametrize("bad_val", [-1, -100, 1.5, float("nan"), float("inf"), True])
def test_sieve_invalid_inputs(bad_val: object, fast_compute_config: ComputeConfig) -> None:
    """Verifica rechazo limpio de entradas inválidas."""
    with pytest.raises(DomainError):
        run_sieve(bad_val, mode="count", config=fast_compute_config)  # type: ignore[arg-type]


def test_sieve_materialization_guard(tmp_path: Path) -> None:
    """Verifica error claro cuando se excede max_materialize en modo collect."""
    cfg = ComputeConfig(max_materialize=10, show_progress=False, quiet=True)
    with pytest.raises(ConfigurationError):
        run_sieve(100, mode="collect", config=cfg)


def test_cross_check_with_sympy(fast_compute_config: ComputeConfig) -> None:
    """Compara criba con sympy.primerange si sympy está instalado."""
    if importlib.util.find_spec("sympy") is None:
        pytest.skip("sympy no instalado")
    import sympy  # type: ignore[import-not-found]

    expected = list(sympy.primerange(1, 5000))
    got = primes_in_range(1, 5000, fast_compute_config)
    assert got == expected