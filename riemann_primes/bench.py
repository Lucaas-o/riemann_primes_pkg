"""Medición empírica de tiempo real y memoria pico para cribas y conteo."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from riemann_primes.config import ComputeConfig, validate_positive_limit
from riemann_primes.counting import count_pi_lucy, count_pi_meissel_lehmer, count_pi_primecount
from riemann_primes.io_utils import ResourceMonitor, write_json
from riemann_primes.sieves import run_sieve


@dataclass(frozen=True)
class BenchmarkRecord:
    """Métrica de una ejecución de benchmark."""

    limit: int
    method: str
    repeat_idx: int
    pi_value: int
    elapsed_s: float
    peak_ram_mb: float
    engine_note: str


def run_benchmarks(
    limits: Sequence[int | float],
    methods: Sequence[str] = ("sieve_count", "lucy", "lehmer"),
    repeat: int = 1,
    config: ComputeConfig | None = None,
) -> list[BenchmarkRecord]:
    """Ejecuta benchmarks deterministas midiendo tiempo real y pico de RAM.

    Complejidad: suma de costes de los métodos seleccionados para cada límite.
    Ejemplo:
        >>> recs = run_benchmarks([1000], methods=("sieve_count", "lucy"), repeat=1)
        >>> len(recs)
        2
    """
    if repeat < 1:
        raise ValueError("repeat debe ser >= 1.")
    cfg = ComputeConfig(show_progress=False, quiet=True) if config is None else config
    records: list[BenchmarkRecord] = []

    for raw_lim in limits:
        n = validate_positive_limit(raw_lim, "limit")
        for method in methods:
            for r_idx in range(1, repeat + 1):
                mon = ResourceMonitor()
                with mon:
                    if method == "sieve_count":
                        summary, _ = run_sieve(n, mode="count", config=cfg)
                        pi_val = summary.count
                        note = f"sieve_mod30(workers={summary.workers_used})"
                    elif method == "lucy":
                        res = count_pi_lucy(n, cfg)
                        pi_val = res.pi_value
                        note = "lucy_dp"
                    elif method == "lehmer":
                        res = count_pi_meissel_lehmer(n, cfg)
                        pi_val = res.pi_value
                        note = "meissel_lehmer"
                    elif method == "primecount":
                        res = count_pi_primecount(n)
                        pi_val = res.pi_value
                        note = "motor externo"
                    else:
                        raise ValueError(f"Método de benchmark desconocido: {method}")

                records.append(
                    BenchmarkRecord(
                        limit=n,
                        method=method,
                        repeat_idx=r_idx,
                        pi_value=pi_val,
                        elapsed_s=mon.elapsed_s,
                        peak_ram_mb=mon.peak_ram_bytes / (1024.0 * 1024.0),
                        engine_note=note,
                    )
                )
    return records


def format_benchmark_table(records: Sequence[BenchmarkRecord], out_json: Path | None = None) -> str:
    """Formatea resultados de benchmark en tabla Markdown y opcionalmente guarda JSON."""
    if out_json is not None:
        write_json(out_json, [asdict(r) for r in records])

    lines = [
        "| N | Método | Rep | pi(N) | Tiempo real (s) | Pico RAM (MB) | Motor |",
        "|---:|:---|---:|---:|---:|---:|:---|",
    ]
    for r in records:
        lines.append(
            f"| {r.limit} | {r.method} | {r.repeat_idx} | {r.pi_value} | "
            f"{r.elapsed_s:.4f} | {r.peak_ram_mb:.2f} | {r.engine_note} |"
        )
    return "\n".join(lines)