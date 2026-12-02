"""Pruebas de alta precisión analítica: li, Li, R, psi, fórmula explícita y ceros."""

import mpmath as mp
import pytest

from riemann_primes.analytic import (
    chebyshev_psi_exact,
    explicit_pi_approximation,
    explicit_psi_formula,
    log_integral_li,
    offset_log_integral_Li,
    riemann_R,
)
from riemann_primes.config import ZerosConfig
from riemann_primes.exceptions import DomainError, PrecisionError
from riemann_primes.zeros import KNOWN_FIRST_ZERO_IMAG, get_zeta_zeros


def test_li_Li_and_R_values() -> None:
    """Verifica li(x), Li(x) y R(x) en puntos de referencia."""
    with mp.workdps(40):
        li_100 = log_integral_li(100, dps=40)
        Li_100 = offset_log_integral_Li(100, dps=40)
        li_2 = log_integral_li(2, dps=40)
        assert abs((li_100 - li_2) - Li_100) < mp.mpf("1e-35")
        assert offset_log_integral_Li(2, dps=40) == mp.mpf(0)

        r_100 = riemann_R(100, dps=40)
        assert r_100.terms_used >= 2
        assert abs(r_100.value - mp.mpf("25.8")) < mp.mpf("1.5")


def test_first_zeta_zero_precision(tmp_zeros_config: ZerosConfig) -> None:
    """Comprueba el primer cero no trivial de zeta(s) contra dígitos conocidos."""
    with mp.workdps(35):
        zeros = get_zeta_zeros(1, config=tmp_zeros_config, show_progress=False)
        assert len(zeros) == 1
        rho1 = zeros[0]
        assert abs(mp.re(rho1) - mp.mpf("0.5")) < mp.mpf("1e-30")
        t1 = mp.im(rho1)
        assert abs(t1 - mp.mpf(KNOWN_FIRST_ZERO_IMAG)) < mp.mpf("1e-30")


def test_explicit_formula_and_psi(tmp_zeros_config: ZerosConfig) -> None:
    """Verifica psi(x) exacta y fórmula explícita real para x > 1."""
    psi_20 = chebyshev_psi_exact(20, dps=35)
    assert psi_20 > mp.mpf(0)
    approx = explicit_psi_formula(100, num_zeros=15, zeros_config=tmp_zeros_config)
    assert abs(mp.im(approx)) == 0
    assert abs(float(approx) - 100.0) < 25.0

    pi_approx = explicit_pi_approximation(100, num_zeros=10, zeros_config=tmp_zeros_config)
    assert abs(mp.im(pi_approx)) == 0


@pytest.mark.parametrize("bad_x", [1, 0.5, 0, -10, float("nan"), True])
def test_analytic_domain_errors(bad_x: object) -> None:
    """Valida rechazo de x <= 1 o no válidos."""
    with pytest.raises(DomainError):
        log_integral_li(bad_x, dps=30)  # type: ignore[arg-type]
    with pytest.raises(DomainError):
        riemann_R(bad_x, dps=30)  # type: ignore[arg-type]


def test_low_dps_rejected() -> None:
    """Verifica que dps insuficiente lance PrecisionError."""
    with pytest.raises(PrecisionError):
        ZerosConfig(dps=5)