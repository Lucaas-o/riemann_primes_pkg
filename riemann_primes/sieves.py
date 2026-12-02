"""Criba segmentada de Eratóstenes con bitset empaquetado mod 30 y aceleración opcional Numba."""

from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Literal

import numpy as np

from riemann_primes.config import ComputeConfig, validate_positive_limit
from riemann_primes.exceptions import ConfigurationError
from riemann_primes.io_utils import ProgressReporter, ensure_parent_dir

try:
    from numba import njit  # type: ignore[import-not-found]

    _HAS_NUMBA = True
except Exception:  # pragma: no cover - fallback cuando numba no está instalado
    njit = None
    _HAS_NUMBA = False

# Residuos coprimos con 30 en [0, 29] (8 residuos por ciclo de 30 -> 1 byte por 30 enteros).
WHEEL30_RESIDUES: tuple[int, ...] = (1, 7, 11, 13, 17, 19, 23, 29)
_RESIDUES_ARR = np.array(WHEEL30_RESIDUES, dtype=np.int64)
_CLEAR_MASKS = np.array([np.uint8(~(1 << i) & 0xFF) for i in range(8)], dtype=np.uint8)
_BIT_MASKS = np.array([np.uint8(1 << i) for i in range(8)], dtype=np.uint8)
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# Inverso multiplicativo módulo 30 para cada residuo coprimo con 30.
_INV_MOD30 = np.zeros(30, dtype=np.int64)
for _r in WHEEL30_RESIDUES:
    for _cand in range(30):
        if (_r * _cand) % 30 == 1:
            _INV_MOD30[_r] = _cand
            break


@dataclass(frozen=True)
class SieveSummary:
    """Resultado de ejecutar una criba segmentada."""

    limit: int
    count: int
    elapsed_s: float
    segments_processed: int
    workers_used: int
    output_path: str | None = None


def simple_primes_up_to(limit: int) -> np.ndarray:
    """Criba base vectorizada hasta `limit` (usada para semillas hasta sqrt(N)).

    Complejidad: O(limit log log limit) tiempo, O(limit) espacio.
    Ejemplo:
        >>> simple_primes_up_to(20).tolist()
        [2, 3, 5, 7, 11, 13, 17, 19]
    """
    n = validate_positive_limit(limit, "limit")
    if n < 2:
        return np.empty(0, dtype=np.int64)
    is_prime = np.ones(n + 1, dtype=bool)
    is_prime[0:2] = False
    bound = math.isqrt(n)
    for p in range(2, bound + 1):
        if is_prime[p]:
            start = p * p
            is_prime[start : n + 1 : p] = False
    return np.flatnonzero(is_prime).astype(np.int64)


if _HAS_NUMBA:

    @njit(cache=True)
    def _mark_bitset_numba(
        bitset: np.ndarray,
        low: int,
        high: int,
        base_primes: np.ndarray,
        residues: np.ndarray,
        clear_masks: np.ndarray,
        inv_mod30: np.ndarray,
    ) -> None:
        """Marca múltiplos compuestos en el bitset mod 30 usando código compilado."""
        n_bytes = bitset.size
        bound = int(math.sqrt(float(high))) + 1
        for i in range(base_primes.size):
            p = int(base_primes[i])
            if p <= 5:
                continue
            if p > bound:
                break
            p2 = p * p
            start = p2 if p2 >= low else ((low + p - 1) // p) * p
            rem = start % 30
            inv_p = int(inv_mod30[p % 30])
            for bit_idx in range(8):
                res = int(residues[bit_idx])
                k = ((res - rem) * inv_p) % 30
                m_res = start + k * p
                if m_res <= high:
                    byte_idx = (m_res - low) // 30
                    mask = clear_masks[bit_idx]
                    for idx in range(byte_idx, n_bytes, p):
                        bitset[idx] &= mask


def _mark_bitset_numpy(
    bitset: np.ndarray,
    low: int,
    high: int,
    base_primes: np.ndarray,
) -> None:
    """Marca múltiplos compuestos en el bitset mod 30 usando slicing vectorizado NumPy."""
    bound = math.isqrt(high)
    for p_raw in base_primes:
        p = int(p_raw)
        if p <= 5:
            continue
        if p > bound:
            break
        p2 = p * p
        start = p2 if p2 >= low else ((low + p - 1) // p) * p
        rem = start % 30
        inv_p = int(_INV_MOD30[p % 30])
        for bit_idx in range(8):
            res = int(_RESIDUES_ARR[bit_idx])
            k = ((res - rem) * inv_p) % 30
            m_res = start + k * p
            if m_res <= high:
                byte_idx = (m_res - low) // 30
                bitset[byte_idx::p] &= _CLEAR_MASKS[bit_idx]


def _sieve_segment_bitset(
    low: int,
    high: int,
    base_primes: np.ndarray,
    use_fast: bool = True,
) -> np.ndarray:
    """Genera y marca el bitset mod 30 para el intervalo [low, high] (low múltiplo de 30).

    Complejidad: O((high - low) log log high) tiempo, O((high - low) / 30) bytes.
    """
    n_bytes = ((high - low) // 30) + 1
    bitset = np.full(n_bytes, 0xFF, dtype=np.uint8)
    if low == 0:
        # 1 no es primo (residuo 1 en byte 0).
        bitset[0] &= _CLEAR_MASKS[0]
    last_base = low + (n_bytes - 1) * 30
    for bit_idx in range(8):
        if last_base + int(_RESIDUES_ARR[bit_idx]) > high:
            bitset[-1] &= _CLEAR_MASKS[bit_idx]

    if use_fast and _HAS_NUMBA:
        _mark_bitset_numba(
            bitset,
            low,
            high,
            base_primes,
            _RESIDUES_ARR,
            _CLEAR_MASKS,
            _INV_MOD30,
        )
    else:
        _mark_bitset_numpy(bitset, low, high, base_primes)
    return bitset


def _extract_primes_from_bitset(bitset: np.ndarray, low: int) -> np.ndarray:
    """Decodifica un bitset mod 30 a un array ordenado de primos int64."""
    bits = np.unpackbits(bitset, bitorder="little").reshape(-1, 8)
    byte_indices, bit_indices = np.nonzero(bits)
    if byte_indices.size == 0:
        return np.empty(0, dtype=np.int64)
    return (low + byte_indices.astype(np.int64) * 30 + _RESIDUES_ARR[bit_indices]).astype(
        np.int64, copy=False
    )


def _sieve_range_worker(args: tuple[int, int, int, np.ndarray, bool]) -> int:
    """Worker de nivel superior (picklable) para conteo paralelo por rangos."""
    start_low, end_high, span, base_primes, use_fast = args
    total = 0
    cur = start_low
    while cur <= end_high:
        seg_high = min(end_high, cur + span - 1)
        bitset = _sieve_segment_bitset(cur, seg_high, base_primes, use_fast=use_fast)
        total += int(_POPCOUNT_LUT[bitset].sum())
        cur = seg_high + 1
    return total


def iter_primes(limit: int | float, config: ComputeConfig | None = None) -> Iterator[int]:
    """Generador de primos <= `limit` con memoria O(sqrt(limit) + segmento).

    Complejidad: O(limit log log limit) tiempo total, O(sqrt(limit) + segment_bytes) memoria.
    Ejemplo:
        >>> list(iter_primes(15))
        [2, 3, 5, 7, 11, 13]
    """
    n = validate_positive_limit(limit, "limit")
    cfg = config or ComputeConfig()
    if n < 2:
        return
    for p in (2, 3, 5):
        if p <= n:
            yield p
    if n < 7:
        return

    root = math.isqrt(n)
    base_primes = simple_primes_up_to(root)
    span = max(30 * 1024, cfg.segment_bytes * 30)

    low = 0
    while low <= n:
        high = min(n, low + span - 1)
        bitset = _sieve_segment_bitset(low, high, base_primes, use_fast=cfg.use_fast)
        primes_chunk = _extract_primes_from_bitset(bitset, low)
        for val in primes_chunk.tolist():
            yield int(val)
        low = high + 1


def primes_in_range(
    low: int | float,
    high: int | float,
    config: ComputeConfig | None = None,
) -> list[int]:
    """Devuelve la lista ordenada de primos en el intervalo cerrado [low, high].

    Complejidad: O((high - low) log log high + sqrt(high)) tiempo,
    O(sqrt(high) + min(high - low, segmento) / 30) memoria.
    Ejemplo:
        >>> primes_in_range(10, 20)
        [11, 13, 17, 19]
    """
    a = validate_positive_limit(low, "low")
    b = validate_positive_limit(high, "high")
    if a > b:
        return []
    cfg = config or ComputeConfig()
    if b - a > cfg.max_materialize:
        raise ConfigurationError(
            f"Intervalo de tamaño {b - a + 1} supera max_materialize={cfg.max_materialize}. "
            "Use iter_primes o run_sieve(..., mode='count')."
        )
    result: list[int] = []
    for p in iter_primes(b, cfg):
        if p >= a:
            result.append(p)
    return result


def run_sieve(
    limit: int | float,
    mode: Literal["count", "collect", "dump"] = "count",
    out_path: Path | None = None,
    config: ComputeConfig | None = None,
) -> tuple[SieveSummary, np.ndarray | None]:
    """Ejecuta la criba segmentada en modo conteo, recolección o volcado a disco.

    Complejidad: O(limit log log limit) tiempo; O(sqrt(limit) + segment_bytes) RAM
    en modos 'count' y 'dump'.
    Ejemplo:
        >>> summary, arr = run_sieve(100, mode="count")
        >>> summary.count
        25
    """
    import time

    n = validate_positive_limit(limit, "limit")
    cfg = config or ComputeConfig()
    t0 = time.perf_counter()

    if n < 2:
        return SieveSummary(n, 0, time.perf_counter() - t0, 0, 1, None), (
            np.empty(0, dtype=np.int64) if mode == "collect" else None
        )

    small_primes = [p for p in (2, 3, 5) if p <= n]
    if n < 7:
        arr = np.array(small_primes, dtype=np.int64) if mode == "collect" else None
        return SieveSummary(n, len(small_primes), time.perf_counter() - t0, 1, 1, None), arr

    root = math.isqrt(n)
    base_primes = simple_primes_up_to(root)
    span = max(30 * 1024, cfg.segment_bytes * 30)
    total_segments = math.ceil((n + 1) / span)
    progress = ProgressReporter(
        total=total_segments,
        desc="Criba segmentada",
        enabled=(cfg.show_progress and not cfg.quiet),
    )

    count = len(small_primes)
    collected_chunks: list[np.ndarray] = []
    if mode == "collect":
        if n > cfg.max_materialize:
            progress.close()
            raise ConfigurationError(
                f"N={n} supera max_materialize={cfg.max_materialize}. "
                "Use mode='count' o mode='dump' para evitar agotamiento de RAM."
            )
        collected_chunks.append(np.array(small_primes, dtype=np.int64))

    dump_handle = None
    out_str: str | None = None
    if mode == "dump":
        if out_path is None:
            progress.close()
            raise ConfigurationError("Debe indicar out_path cuando mode='dump'.")
        ensure_parent_dir(out_path)
        dump_handle = out_path.open("wb")
        np.array(small_primes, dtype=np.int64).tofile(dump_handle)
        out_str = str(out_path)

    workers_used = 1
    try:
        if mode == "count" and cfg.workers > 1 and total_segments >= 4:
            workers_used = min(cfg.workers, total_segments)
            chunks_per_worker = math.ceil(total_segments / workers_used)
            tasks: list[tuple[int, int, int, np.ndarray, bool]] = []
            cur = 0
            for _ in range(workers_used):
                if cur > n:
                    break
                w_high = min(n, cur + chunks_per_worker * span - 1)
                tasks.append((cur, w_high, span, base_primes, cfg.use_fast))
                cur = w_high + 1
            with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
                for sub_count in pool.map(_sieve_range_worker, tasks):
                    count += sub_count
                    progress.update(chunks_per_worker)
        else:
            low = 0
            while low <= n:
                high = min(n, low + span - 1)
                bitset = _sieve_segment_bitset(low, high, base_primes, use_fast=cfg.use_fast)
                if mode == "count":
                    count += int(_POPCOUNT_LUT[bitset].sum())
                else:
                    primes_chunk = _extract_primes_from_bitset(bitset, low)
                    count += int(primes_chunk.size)
                    if mode == "collect":
                        collected_chunks.append(primes_chunk)
                    elif mode == "dump" and dump_handle is not None:
                        primes_chunk.astype(np.int64, copy=False).tofile(dump_handle)
                progress.update(1)
                low = high + 1
    finally:
        progress.close()
        if dump_handle is not None:
            dump_handle.close()

    elapsed = time.perf_counter() - t0
    summary = SieveSummary(
        limit=n,
        count=count,
        elapsed_s=elapsed,
        segments_processed=total_segments,
        workers_used=workers_used,
        output_path=out_str,
    )
    if mode == "collect":
        full_arr = (
            np.concatenate(collected_chunks)
            if collected_chunks
            else np.empty(0, dtype=np.int64)
        )
        return summary, full_arr
    return summary, None
