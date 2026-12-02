"""Función Z(t) de Riemann-Siegel y localización de ceros en la línea crítica."""

from dataclasses import dataclass
import math

import mpmath as mp
import numpy as np

from riemann_primes.exceptions import DomainError, PrecisionError


@dataclass(frozen=True)
class SiegelZero:
    """Cero localizado por cambio de signo en Z(t)."""

    t: float
    z_value: float


def riemann_siegel_theta(t: float, dps: int = 30) -> mp.mpf:
    """Calcula la función theta(t) de Riemann-Siegel en alta precisión.

    theta(t) = Im(ln Gamma(1/4 + i*t/2)) - (t / 2) * ln(pi).
    Complejidad: O(M(dps)).
    """
    if isinstance(t, bool) or not isinstance(t, (int, float, mp.mpf)):
        raise DomainError(f"t debe ser numérico, recibido: {type(t).__name__}")
    if dps < 15:
        raise PrecisionError("dps debe ser al menos 15.")
    with mp.workdps(dps):
        tm = mp.mpf(t)
        if mp.isnan(tm) or mp.isinf(tm):
            raise DomainError(f"t debe ser finito, recibido: {t}")
        s = mp.mpc(mp.mpf("0.25"), tm * mp.mpf("0.5"))
        return mp.im(mp.loggamma(s)) - (tm * mp.mpf("0.5")) * mp.log(mp.pi)


def _theta_asymptotic(t: float) -> float:
    """Aproximación asintótica rápida de theta(t) para t >= 10."""
    return (
        0.5 * t * math.log(t / (2.0 * math.pi))
        - 0.5 * t
        - math.pi / 8.0
        + 1.0 / (48.0 * t)
        + 7.0 / (5760.0 * (t ** 3))
    )


def _rs_c0(p: float) -> float:
    """Primer término corrector C_0(p) de la fórmula de Riemann-Siegel."""
    denom = math.cos(2.0 * math.pi * p)
    if abs(denom) < 1e-7:
        # Límite suave en p = 1/4 y p = 3/4 (evita 0/0).
        eps = p - (0.25 if p < 0.5 else 0.75)
        return (-1.0 if p < 0.5 else 1.0) * (
            0.7071067811865475 - 0.5553603672697958 * eps
        )
    num = math.cos(2.0 * math.pi * (p * p - p - 1.0 / 16.0))
    return num / denom


def riemann_siegel_Z_fast(t: float) -> float:
    """Evalúa Z(t) mediante la fórmula asintótica de Riemann-Siegel en float64.

    Para t < 10 recurre a evaluación directa en mpmath.
    Complejidad: O(sqrt(t)) tiempo, O(sqrt(t)) memoria vectorizada.
    """
    if isinstance(t, bool) or not isinstance(t, (int, float)):
        raise DomainError(f"t debe ser real, recibido: {type(t).__name__}")
    tf = float(t)
    if math.isnan(tf) or math.isinf(tf):
        raise DomainError(f"t debe ser finito, recibido: {t}")
    if abs(tf) < 50.0:
        return float(riemann_siegel_Z(tf, dps=25, fast=False))

    sign = 1.0
    if tf < 0.0:
        tf = -tf
    theta = _theta_asymptotic(tf)
    a = math.sqrt(tf / (2.0 * math.pi))
    n_terms = int(math.floor(a))
    p = a - n_terms

    ns = np.arange(1, n_terms + 1, dtype=np.float64)
    main_sum = 2.0 * float(np.sum(np.cos(theta - tf * np.log(ns)) / np.sqrt(ns)))
    rem_sign = 1.0 if ((n_terms - 1) % 2 == 0) else -1.0
    remainder = rem_sign * (a ** -0.5) * _rs_c0(p)
    return sign * (main_sum + remainder)


def riemann_siegel_Z(t: float, dps: int = 30, fast: bool = False) -> float:
    """Evalúa la función real Z(t) = exp(i*theta(t)) * zeta(1/2 + i*t).

    Complejidad: O(sqrt(t)) con `fast=True`, o coste de `mp.zeta` con `fast=False`.
    Ejemplo:
        >>> abs(riemann_siegel_Z(14.1347251417, fast=True)) < 1e-6
        True
    """
    if fast:
        return riemann_siegel_Z_fast(float(t))
    if dps < 15:
        raise PrecisionError("dps debe ser al menos 15.")
    with mp.workdps(dps):
        tm = mp.mpf(t)
        theta = riemann_siegel_theta(tm, dps=dps)
        z_val = mp.exp(mp.mpc(0, theta)) * mp.zeta(mp.mpc(mp.mpf("0.5"), tm))
        return float(mp.re(z_val))


def find_zeros_by_sign_change(
    t_min: float,
    t_max: float,
    step: float = 0.25,
    tol: float = 1e-10,
    fast: bool = True,
    dps: int = 30,
) -> list[SiegelZero]:
    """Localiza ceros de Z(t) en [t_min, t_max] por cambio de signo y bisección.

    Complejidad: O(((t_max - t_min) / step) * coste_Z + K * log(step / tol)).
    """
    if t_min >= t_max:
        raise DomainError("t_min debe ser estrictamente menor que t_max.")
    if step <= 0:
        raise DomainError("step debe ser positivo.")
    if tol <= 0:
        raise DomainError("tol debe ser positivo.")

    eval_fn = (lambda v: riemann_siegel_Z_fast(v)) if fast else (lambda v: riemann_siegel_Z(v, dps=dps, fast=False))
    zeros: list[SiegelZero] = []
    t_left = float(t_min)
    z_left = eval_fn(t_left)

    while t_left < t_max:
        t_right = min(float(t_max), t_left + step)
        z_right = eval_fn(t_right)
        if z_left == 0.0:
            zeros.append(SiegelZero(t=t_left, z_value=0.0))
        elif (z_left < 0.0 < z_right) or (z_left > 0.0 > z_right):
            lo, hi = t_left, t_right
            zlo = z_left
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if hi - lo <= tol:
                    break
                zmid = eval_fn(mid)
                if zmid == 0.0:
                    lo = hi = mid
                    break
                if (zlo < 0.0 < zmid) or (zlo > 0.0 > zmid):
                    hi = mid
                else:
                    lo = mid
                    zlo = zmid
            t_root = 0.5 * (lo + hi)
            zeros.append(SiegelZero(t=t_root, z_value=eval_fn(t_root)))
        t_left = t_right
        z_left = z_right

    return zeros
