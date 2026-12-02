"""Análisis de brechas entre primos y carrera de primos de Chebyshev."""

from dataclasses import dataclass
import math

from riemann_primes.config import ComputeConfig, validate_positive_limit
from riemann_primes.exceptions import DomainError
from riemann_primes.sieves import iter_primes


@dataclass(frozen=True)
class GapRecord:
    """Registro de una brecha récord entre primos consecutivos."""

    p_prev: int
    p_next: int
    gap: int
    cramer_ratio: float


@dataclass(frozen=True)
class PrimeGapsReport:
    """Resumen del análisis de brechas entre primos hasta `limit`."""

    limit: int
    prime_count: int
    max_gap: int
    max_gap_pair: tuple[int, int]
    mean_gap: float
    log_limit: float
    twin_primes: int
    max_cramer_ratio: float
    records: list[GapRecord]


@dataclass(frozen=True)
class RaceCheckpoint:
    """Estado de la carrera de primos mod `modulus` en un punto `x`."""

    x: int
    count_r1: int
    count_r2: int
    diff_r2_minus_r1: int


@dataclass(frozen=True)
class ChebyshevRaceReport:
    """Resultado de comparar pi(x; q, r2) frente a pi(x; q, r1)."""

    limit: int
    modulus: int
    residue_1: int
    residue_2: int
    final_count_r1: int
    final_count_r2: int
    r2_lead_fraction: float
    first_r1_lead_x: int | None
    checkpoints: list[RaceCheckpoint]


def analyze_prime_gaps(
    limit: int | float,
    config: ComputeConfig | None = None,
) -> PrimeGapsReport:
    """Analiza brechas p_{n+1} - p_n en streaming con memoria O(sqrt(N) + segmento).

    Compara la brecha máxima observada con la cota heurística de Cramér (ln p)^2.
    Complejidad: O(N log log N) tiempo, O(sqrt(N) + segment_bytes) memoria.
    """
    n = validate_positive_limit(limit, "limit")
    if n < 3:
        raise DomainError("Se requiere limit >= 3 para analizar brechas entre primos.")
    cfg = config or ComputeConfig(show_progress=False, quiet=True)

    prev = 0
    count = 0
    max_gap = 0
    max_pair = (0, 0)
    twin_primes = 0
    max_cramer_ratio = 0.0
    records: list[GapRecord] = []

    for p in iter_primes(n, cfg):
        count += 1
        if prev > 0:
            gap = p - prev
            if gap == 2:
                twin_primes += 1
            ln_p = math.log(prev)
            cramer = gap / (ln_p * ln_p) if ln_p > 0 else 0.0
            if cramer > max_cramer_ratio:
                max_cramer_ratio = cramer
            if gap > max_gap:
                max_gap = gap
                max_pair = (prev, p)
                records.append(GapRecord(p_prev=prev, p_next=p, gap=gap, cramer_ratio=cramer))
        prev = p

    mean_gap = (prev - 2) / max(1, count - 1) if count > 1 else 0.0
    return PrimeGapsReport(
        limit=n,
        prime_count=count,
        max_gap=max_gap,
        max_gap_pair=max_pair,
        mean_gap=mean_gap,
        log_limit=math.log(n),
        twin_primes=twin_primes,
        max_cramer_ratio=max_cramer_ratio,
        records=records,
    )


def chebyshev_prime_race(
    limit: int | float,
    modulus: int = 4,
    residue_1: int = 1,
    residue_2: int = 3,
    num_checkpoints: int = 20,
    config: ComputeConfig | None = None,
) -> ChebyshevRaceReport:
    """Evalúa la carrera de primos de Chebyshev entre dos residuos módulo `modulus`.

    Por defecto compara pi(x; 4, 3) frente a pi(x; 4, 1).
    Complejidad: O(N log log N) tiempo, O(sqrt(N) + segment_bytes) memoria.
    """
    n = validate_positive_limit(limit, "limit")
    if n < 5:
        raise DomainError("Se requiere limit >= 5 para la carrera de primos.")
    if modulus < 3:
        raise DomainError("modulus debe ser >= 3.")
    cfg = config or ComputeConfig(show_progress=False, quiet=True)

    c1 = 0
    c2 = 0
    r2_leads = 0
    total_seen = 0
    first_r1_lead: int | None = None

    step = max(1, n // max(1, num_checkpoints))
    next_cp = step
    checkpoints: list[RaceCheckpoint] = []

    for p in iter_primes(n, cfg):
        rem = p % modulus
        if rem == residue_1:
            c1 += 1
        elif rem == residue_2:
            c2 += 1
        else:
            continue

        total_seen += 1
        if c2 > c1:
            r2_leads += 1
        elif c1 > c2 and first_r1_lead is None:
            first_r1_lead = p

        while next_cp <= p and len(checkpoints) < num_checkpoints:
            checkpoints.append(
                RaceCheckpoint(
                    x=next_cp,
                    count_r1=c1,
                    count_r2=c2,
                    diff_r2_minus_r1=c2 - c1,
                )
            )
            next_cp += step

    if not checkpoints or checkpoints[-1].x != n:
        checkpoints.append(
            RaceCheckpoint(x=n, count_r1=c1, count_r2=c2, diff_r2_minus_r1=c2 - c1)
        )

    lead_frac = r2_leads / max(1, total_seen)
    return ChebyshevRaceReport(
        limit=n,
        modulus=modulus,
        residue_1=residue_1,
        residue_2=residue_2,
        final_count_r1=c1,
        final_count_r2=c2,
        r2_lead_fraction=lead_frac,
        first_r1_lead_x=first_r1_lead,
        checkpoints=checkpoints,
    )
