"""Funciones analíticas de alta precisión: li, Li, R, psi exacta y fórmulas explícitas."""

from dataclasses import dataclass
import math
from typing import Sequence

import mpmath as mp

from riemann_primes.config import ComputeConfig, ZerosConfig, validate_positive_limit
from riemann_primes.exceptions import DomainError
from riemann_primes.sieves import simple_primes_up_to
from riemann_primes.zeros import get_zeta_zeros


def _moebius(n: int) -> int:
    """Calcula la función de Möbius mu(n) para n >= 1."""
    if n == 1:
        return 1
    factors = 0
    d = 2
    rem = n
    while d * d <= rem:
        if rem % d == 0:
            rem //= d
            if rem % d == 0:
                return 0
            factors += 1
        d += 1 if d == 2 else 2
    if rem > 1:
        factors += 1
    return -1 if (factors % 2 == 1) else 1


def _validate_x_gt_one(x: float | int | mp.mpf) -> mp.mpf:
    """Valida que x sea un número real estrictamente mayor que 1."""
    if isinstance(x, bool) or not isinstance(x, (int, float, mp.mpf)):
        raise DomainError(f"x debe ser real > 1, recibido: {type(x).__name__}")
    xm = mp.mpf(x)
    if mp.isnan(xm) or mp.isinf(xm) or xm <= 1:
        raise DomainError(f"x debe ser real finito y estrictamente > 1, recibido: {x}")
    return xm


def log_integral_li(x: float | int | mp.mpf, dps: int = 40) -> mp.mpf:
    """Integral logarítmica no desplazada li(x) = Ei(ln x) para x > 1.

    Convención del proyecto: li(x) = Ei(ln x), mientras que Li(x) = li(x) - li(2).
    Complejidad: O(M(dps)) según precisión `dps` de mpmath.
    Ejemplo:
        >>> abs(log_integral_li(10, dps=30) - mp.mpf("6.1655995047872979")) < mp.mpf("1e-12")
        True
    """
    xm = _validate_x_gt_one(x)
    old_dps = mp.mp.dps
    mp.mp.dps = dps
    try:
        return mp.ei(mp.log(xm))
    finally:
        mp.mp.dps = old_dps


def offset_log_integral_Li(x: float | int | mp.mpf, dps: int = 40) -> mp.mpf:
    """Integral logarítmica desplazada Li(x) = li(x) - li(2) para x > 1.

    Para x = 2 vale 0; para x > 2 elimina la singularidad en 1 en el integrando 1/ln t.
    Complejidad: O(M(dps)).
    Ejemplo:
        >>> offset_log_integral_Li(2, dps=30) == mp.mpf(0)
        True
    """
    xm = _validate_x_gt_one(x)
    old_dps = mp.mp.dps
    mp.mp.dps = dps
    try:
        return mp.ei(mp.log(xm)) - mp.ei(mp.log(2))
    finally:
        mp.mp.dps = old_dps


def pnt_approximations(x: float | int | mp.mpf, dps: int = 40) -> dict[str, mp.mpf]:
    """Devuelve aproximaciones clásicas asociadas al Teorema de los Números Primos.

    Incluye x / ln(x), x / (ln(x) - 1) y la cota histórica x / (ln(x) - 1.08366).
    Complejidad: O(M(dps)).
    """
    xm = _validate_x_gt_one(x)
    old_dps = mp.mp.dps
    mp.mp.dps = dps
    try:
        lx = mp.log(xm)
        res: dict[str, mp.mpf] = {"x_over_log": xm / lx}
        if lx > 1:
            res["x_over_log_minus_1"] = xm / (lx - 1)
        if lx > mp.mpf("1.08366"):
            res["x_over_log_minus_1_08366"] = xm / (lx - mp.mpf("1.08366"))
        return res
    finally:
        mp.mp.dps = old_dps


@dataclass(frozen=True)
class GramSeriesResult:
    """Resultado de evaluar la función R de Riemann mediante la serie de Gram."""

    value: mp.mpf
    terms_used: int
    last_abs_term: mp.mpf


def riemann_R(
    x: float | int | mp.mpf,
    dps: int = 40,
    tol: str = "1e-30",
    max_terms: int = 200,
) -> GramSeriesResult:
    """Evalúa R(x) = sum_{n>=1} (mu(n) / n) * li(x^{1/n}) en alta precisión.

    Nota numérica: x^{1/n} = exp((ln x) / n) evita desbordamientos o pérdida de
    precisión cuando x es grande y n crece. El número de términos relevantes
    crece lentamente con ln(x): mientras x^{1/n} > 1, los términos decrecen
    rápidamente cuando n > ln(x) / ln(ln(x)).
    Complejidad: O(terms_used * M(dps)).
    Ejemplo:
        >>> riemann_R(100, dps=30).terms_used > 1
        True
    """
    xm = _validate_x_gt_one(x)
    old_dps = mp.mp.dps
    mp.mp.dps = dps
    try:
        ln_x = mp.log(xm)
        eps = mp.mpf(tol)
        total = mp.mpf(0)
        terms = 0
        last_abs = mp.mpf(0)
        for n in range(1, max_terms + 1):
            mu_n = _moebius(n)
            if mu_n == 0:
                continue
            # x^{1/n} = exp(ln(x) / n); si (ln x)/n es minúsculo, li(exp(u)) ~ ln(u) + gamma.
            u = ln_x / n
            if u < mp.mpf("1e-35"):
                break
            x_root = mp.exp(u)
            term = (mp.mpf(mu_n) / n) * mp.ei(mp.log(x_root))
            total += term
            last_abs = abs(term)
            terms = n
            if n > 2 and last_abs < eps * max(mp.mpf("1"), abs(total)):
                break
        return GramSeriesResult(value=total, terms_used=terms, last_abs_term=last_abs)
    finally:
        mp.mp.dps = old_dps


def chebyshev_psi_exact(x: int | float, dps: int = 40) -> mp.mpf:
    """Calcula psi(x) = sum_{p^k <= x} ln(p) de forma exacta para x moderado.

    Complejidad: O(x log log x) tiempo, O(x) espacio (adecuado para x <= 10^7).
    Ejemplo:
        >>> abs(chebyshev_psi_exact(10, dps=30) - mp.log(840)) < mp.mpf("1e-20")
        True
    """
    n = validate_positive_limit(x, "x")
    if n < 2:
        return mp.mpf(0)
    old_dps = mp.mp.dps
    mp.mp.dps = dps
    try:
        primes = simple_primes_up_to(n)
        total = mp.mpf(0)
        for p_raw in primes:
            p = int(p_raw)
            ln_p = mp.log(p)
            pk = p
            while pk <= n:
                total += ln_p
                if pk > n // p:
                    break
                pk *= p
        return total
    finally:
        mp.mp.dps = old_dps


def explicit_psi_formula(
    x: float | int | mp.mpf,
    num_zeros: int = 50,
    zeros: Sequence[mp.mpc] | None = None,
    zeros_config: ZerosConfig | None = None,
) -> mp.mpf:
    """Aproximación truncada de la fórmula explícita de von Mangoldt para psi_0(x):
        psi_0(x) = x - sum_{|gamma| <= T} (x^rho / rho) - ln(2*pi) - 0.5 * ln(1 - x^{-2})
    donde x^rho = exp(rho * ln x) en aritmética compleja de alta precisión y se
    suman pares conjugados rho y conj(rho) para obtener un valor real limpio.

    Complejidad: O(num_zeros * M(dps)).
    Ejemplo:
        >>> val = explicit_psi_formula(100, num_zeros=10, zeros_config=ZerosConfig(dps=30))
        >>> mp.im(val) == 0
        True
    """
    xm = _validate_x_gt_one(x)
    z_cfg = zeros_config or ZerosConfig()
    old_dps = mp.mp.dps
    mp.mp.dps = z_cfg.dps
    try:
        rho_list = (
            list(zeros[:num_zeros])
            if zeros is not None
            else get_zeta_zeros(num_zeros, z_cfg, show_progress=False)
        )
        ln_x = mp.log(xm)
        # Suma por pares conjugados: 2 * Re(exp(rho * ln x) / rho) ya que Re(1/2 + i*t) = 1/2.
        zero_sum = mp.mpf(0)
        for rho in rho_list:
            term_complex = mp.exp(rho * ln_x) / rho
            zero_sum += 2 * mp.re(term_complex)

        log_2pi = mp.log(2 * mp.pi)
        trivial_term = mp.mpf("0.5") * mp.log(1 - xm ** (-2))
        psi_approx = xm - zero_sum - log_2pi - trivial_term
        return mp.re(psi_approx)
    finally:
        mp.mp.dps = old_dps


def explicit_pi_approximation(
    x: float | int | mp.mpf,
    num_zeros: int = 50,
    zeros: Sequence[mp.mpc] | None = None,
    zeros_config: ZerosConfig | None = None,
) -> mp.mpf:
    """APROXIMACIÓN TRUNCADA Y DIDÁCTICA de pi(x) vía R(x) - sum_rho R(x^rho).

    AVISO: No es una fórmula exacta; truncar la suma de ceros produce oscilaciones
    tipo fenómeno de Gibbs y no reproduce los escalones discretos de pi(x).
    Complejidad: O(num_zeros * terms_R * M(dps)).
    """
    xm = _validate_x_gt_one(x)
    z_cfg = zeros_config or ZerosConfig()
    old_dps = mp.mp.dps
    mp.mp.dps = z_cfg.dps
    try:
        rho_list = (
            list(zeros[:num_zeros])
            if zeros is not None
            else get_zeta_zeros(num_zeros, z_cfg, show_progress=False)
        )
        ln_x = mp.log(xm)
        r_main = riemann_R(xm, dps=z_cfg.dps).value
        oscillation = mp.mpf(0)
        for rho in rho_list:
            # x^rho = exp(rho * ln x); evaluamos R en parte real o promedio conjugado.
            z_pow = mp.exp(rho * ln_x)
            # Para rho = 1/2 + i*t y conj(rho) = 1/2 - i*t, sumamos 2 * Re(R(z_pow)).
            r_z = mp.re(mp.nsum(lambda k: (_moebius(int(k)) / k) * mp.ei((rho * ln_x) / k), [1, 25]))
            oscillation += 2 * r_z
        return mp.re(r_main - oscillation)
    finally:
        mp.mp.dps = old_dps