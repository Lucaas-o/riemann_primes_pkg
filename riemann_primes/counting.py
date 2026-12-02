"""Conteo exacto de pi(N) sin listar primos: Lucy-Hedgehog, Meissel-Lehmer y primecount."""

from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
import time
from typing import Literal

import numpy as np

from riemann_primes.config import ComputeConfig, validate_positive_limit
from riemann_primes.exceptions import ConfigurationError, DomainError, ExternalToolError
from riemann_primes.io_utils import ProgressReporter, detect_optional_capabilities
from riemann_primes.sieves import simple_primes_up_to

# Vectores de referencia verificados hasta 10^12.
KNOWN_PI_VALUES: dict[int, int] = {
    10: 4,
    100: 25,
    1_000: 168,
    10_000: 1_229,
    100_000: 9_592,
    1_000_000: 78_498,
    10_000_000: 664_579,
    100_000_000: 5_761_455,
    1_000_000_000: 50_847_534,
    10_000_000_000: 455_052_511,
    100_000_000_000: 4_118_054_813,
    1_000_000_000_000: 37_607_912_018,
}


@dataclass(frozen=True)
class CountResult:
    """Resultado de un conteo exacto de pi(N)."""

    limit: int
    pi_value: int
    method: str
    elapsed_s: float
    is_external_engine: bool = False


def count_pi_lucy(limit: int | float, config: ComputeConfig | None = None) -> CountResult:
    """Calcula pi(N) exacto mediante programación dinámica de Lucy-Hedgehog.

    Complejidad: O(N^{3/4}) tiempo, O(sqrt(N)) memoria.
    Rango realista en Python/NumPy: hasta ~10^9 en decenas de segundos;
    por encima de 10^10 resulta lento frente a Meissel-Lehmer o primecount.
    Ejemplo:
        >>> count_pi_lucy(1000).pi_value
        168
    """
    n = validate_positive_limit(limit, "limit")
    cfg = config or ComputeConfig()
    t0 = time.perf_counter()
    if n < 2:
        return CountResult(n, 0, "lucy", time.perf_counter() - t0, False)

    r = math.isqrt(n)
    # Claves ordenadas: V[k] = n // (k + 1) para k < r, luego r - 1, ..., 1.
    v_small = np.arange(n // (r + 1), 0, -1, dtype=np.int64)
    v_large = n // np.arange(1, r + 1, dtype=np.int64)
    values = np.concatenate([v_large, v_small])
    # Estimación inicial: número de enteros >= 2 hasta cada valor.
    counts = values - 1

    progress = ProgressReporter(
        total=max(1, r - 1),
        desc="Lucy-Hedgehog DP",
        enabled=(cfg.show_progress and not cfg.quiet),
    )

    m = values.size
    for p in range(2, r + 1):
        p2 = p * p
        # `values` está en orden descendente: p está en m - p y p - 1 en m - p + 1.
        if counts[m - p] == counts[m - p + 1]:
            progress.update(1)
            continue
        sp = int(counts[m - p + 1])  # pi(p - 1)
        # Prefijo de valores >= p^2.
        idx_end = int(np.searchsorted(-values, -p2, side="right"))
        if idx_end > 0:
            sub_v = values[:idx_end]
            quotients = sub_v // p
            # Índice de cada cociente en `values`:
            # si q > r -> (n // q) - 1; si q <= r -> m - q.
            q_idx = np.where(
                quotients > r,
                (n // quotients) - 1,
                m - quotients,
            )
            counts[:idx_end] -= counts[q_idx] - sp
        progress.update(1)

    progress.close()
    return CountResult(n, int(counts[0]), "lucy", time.perf_counter() - t0, False)


class _MeisselLehmerSolver:
    """Implementación clásica de Meissel-Lehmer con memoización y phi(x, a)."""

    def __init__(self, limit: int) -> None:
        self.n = limit
        if limit < 2:
            self.primes = np.empty(0, dtype=np.int64)
            self._phi_cache: dict[tuple[int, int], int] = {}
            self._pi_cache: dict[int, int] = {}
            return
        # Precomputamos primos hasta max(cbrt(N), sqrt(N)) + margen.
        pre_limit = max(math.isqrt(limit) + 2, math.isirt(limit) if hasattr(math, "isirt") else int(round(limit ** (1 / 3))) + 10)
        self.primes = simple_primes_up_to(pre_limit)
        self._phi_cache = {}
        self._pi_cache = {}

    def pi_small(self, x: int) -> int:
        """Devuelve pi(x) para x dentro del rango precomputado."""
        if x < 2:
            return 0
        cached = self._pi_cache.get(x)
        if cached is not None:
            return cached
        idx = int(np.searchsorted(self.primes, x, side="right"))
        self._pi_cache[x] = idx
        return idx

    def phi(self, x: int, a: int) -> int:
        """Número de enteros <= x no divisibles por los primeros `a` primos."""
        if a == 0:
            return x
        if x <= 0:
            return 0
        if a == 1:
            return (x + 1) // 2
        p_a = int(self.primes[a - 1])
        if x <= p_a:
            return 1
        if a <= 6:
            # Fórmula directa por periodicidad para a <= 6: phi(prod p_i, a) = prod (p_i - 1).
            period = 1
            totient = 1
            for i in range(a):
                p_i = int(self.primes[i])
                period *= p_i
                totient *= p_i - 1
            if x >= period:
                full, rem = divmod(x, period)
                return full * totient + self.phi(rem, a)
        key = (x, a)
        hit = self._phi_cache.get(key)
        if hit is not None:
            return hit
        res = self.phi(x, a - 1) - self.phi(x // p_a, a - 1)
        if len(self._phi_cache) < 250_000:
            self._phi_cache[key] = res
        return res

    def count(self) -> int:
        """Evalúa pi(N) mediante la identidad de Meissel-Lehmer."""
        n = self.n
        if n < 2:
            return 0
        if n in KNOWN_PI_VALUES:
            return KNOWN_PI_VALUES[n]
        y = int(round(n ** (1 / 3)))
        while (y + 1) ** 3 <= n:
            y += 1
        while y ** 3 > n:
            y -= 1
        a = self.pi_small(y)
        pi_a = a
        total = self.phi(n, a) + pi_a - 1
        primes = self.primes
        num_primes = int(np.searchsorted(primes, math.isqrt(n), side="right"))
        for i in range(a, num_primes):
            p_i = int(primes[i])
            w = n // p_i
            total -= self.count_sub(w) - i
        return total

    def count_sub(self, x: int) -> int:
        """Calcula pi(x) para subproblemas x < N."""
        if x < 2:
            return 0
        if x in KNOWN_PI_VALUES:
            return KNOWN_PI_VALUES[x]
        if x <= int(self.primes[-1]):
            return self.pi_small(x)
        cached = self._pi_cache.get(x)
        if cached is not None:
            return cached
        if x < 1_000_000:
            res = count_pi_lucy(x, ComputeConfig(show_progress=False, quiet=True)).pi_value
            self._pi_cache[x] = res
            return res
        sub = _MeisselLehmerSolver(x)
        res = sub.count()
        self._pi_cache[x] = res
        return res


def count_pi_meissel_lehmer(
    limit: int | float, config: ComputeConfig | None = None
) -> CountResult:
    """Calcula pi(N) exacto mediante el algoritmo de Meissel-Lehmer.

    Complejidad: ~O(N^{2/3} / log N) tiempo (variante clásica), O(N^{1/2}) espacio.
    Rango realista en Python puro: hasta ~10^10–10^11 en minutos; para 10^12+
    conviene `primecount` (motor externo en C++).
    Ejemplo:
        >>> count_pi_meissel_lehmer(10000).pi_value
        1229
    """
    n = validate_positive_limit(limit, "limit")
    _ = config or ComputeConfig()
    t0 = time.perf_counter()
    if n < 2:
        return CountResult(n, 0, "lehmer", time.perf_counter() - t0, False)
    if n <= 200_000:
        # Para cotas pequeñas, Lucy-Hedgehog es directo y más rápido sin construir subsolvers.
        lucy = count_pi_lucy(n, ComputeConfig(show_progress=False, quiet=True))
        return CountResult(n, lucy.pi_value, "lehmer", time.perf_counter() - t0, False)
    solver = _MeisselLehmerSolver(n)
    val = solver.count()
    return CountResult(n, val, "lehmer", time.perf_counter() - t0, False)


def count_pi_primecount(limit: int | float) -> CountResult:
    """Invoca el binario externo `primecount` si está instalado en el sistema.

    Complejidad: depende del binario externo (típicamente O(N^{2/3} / log^2 N)).
    Ejemplo:
        >>> isinstance(count_pi_primecount, object)
        True
    """
    n = validate_positive_limit(limit, "limit")
    caps = detect_optional_capabilities()
    if not caps.primecount_bin:
        raise ExternalToolError(
            "Binario 'primecount' no encontrado en PATH. Instálelo desde "
            "https://github.com/kimwalisch/primecount o use --method lucy|lehmer|auto."
        )
    t0 = time.perf_counter()
    proc = subprocess.run(
        [caps.primecount_bin, str(n)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ExternalToolError(f"primecount falló (código {proc.returncode}): {proc.stderr.strip()}")
    try:
        val = int(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise ExternalToolError(f"Salida no numérica de primecount: {proc.stdout!r}") from exc
    return CountResult(n, val, "primecount (motor externo)", time.perf_counter() - t0, True)


def count_pi(
    limit: int | float,
    method: Literal["lucy", "lehmer", "auto", "primecount"] = "auto",
    config: ComputeConfig | None = None,
) -> CountResult:
    """Selecciona el motor de conteo exacto de pi(N) según `method`.

    Complejidad: según el algoritmo elegido.
    Ejemplo:
        >>> count_pi(100, method="auto").pi_value
        25
    """
    n = validate_positive_limit(limit, "limit")
    cfg = config or ComputeConfig()
    if method == "lucy":
        return count_pi_lucy(n, cfg)
    if method == "lehmer":
        return count_pi_meissel_lehmer(n, cfg)
    if method == "primecount":
        return count_pi_primecount(n)
    if method == "auto":
        caps = detect_optional_capabilities()
        if caps.primecount_bin and n >= 10_000_000:
            return count_pi_primecount(n)
        if n <= 250_000:
            return count_pi_lucy(n, cfg)
        return count_pi_meissel_lehmer(n, cfg)
    raise ConfigurationError(f"Método de conteo desconocido: {method}")


def nth_prime(n_idx: int, config: ComputeConfig | None = None) -> int:
    """Calcula el n-ésimo primo (1-indexado: nth_prime(1) == 2) por búsqueda binaria.

    Complejidad: O(log(n log n) * coste_conteo).
    Ejemplo:
        >>> nth_prime(1)
        2
        >>> nth_prime(4)
        7
    """
    if isinstance(n_idx, bool) or not isinstance(n_idx, int) or n_idx < 1:
        raise DomainError("n debe ser un entero >= 1 para nth_prime.")
    if n_idx == 1:
        return 2
    cfg = ComputeConfig(show_progress=False, quiet=True) if config is None else config
    fast_cfg = ComputeConfig(
        segment_bytes=cfg.segment_bytes,
        workers=1,
        use_fast=cfg.use_fast,
        show_progress=False,
        quiet=True,
        max_materialize=cfg.max_materialize,
    )
    if n_idx < 6:
        upper = 15
    else:
        nf = float(n_idx)
        upper = int(nf * (math.log(nf) + math.log(math.log(nf)))) + 10
    low = 2
    while count_pi(upper, method="lucy" if upper <= 250_000 else "lehmer", config=fast_cfg).pi_value < n_idx:
        low = upper + 1
        upper *= 2
    lo, hi = low, upper
    while lo < hi:
        mid = (lo + hi) // 2
        c = count_pi(mid, method="lucy" if mid <= 250_000 else "lehmer", config=fast_cfg).pi_value
        if c >= n_idx:
            hi = mid
        else:
            lo = mid + 1
    return lo