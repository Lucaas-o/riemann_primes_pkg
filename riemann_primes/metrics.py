"""Métricas de convergencia, cotas de Schoenfeld y exportación tabular."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np

from riemann_primes.analytic import (
    chebyshev_psi_exact,
    log_integral_li,
    offset_log_integral_Li,
    pnt_approximations,
    riemann_R,
)
from riemann_primes.config import ComputeConfig, validate_positive_limit
from riemann_primes.counting import KNOWN_PI_VALUES, count_pi
from riemann_primes.exceptions import DomainError
from riemann_primes.io_utils import write_json

SCHOENFELD_CONSTANT = 1.0 / (8.0 * math.pi)  # ~ 0.039788735772973836


@dataclass(frozen=True)
class MetricRow:
    """Métricas calculadas en un punto x de la malla."""

    x: int
    pi_exact: int
    Li_x: float
    li_x: float
    R_x: float
    x_over_log_x: float
    err_abs_Li: float
    err_abs_R: float
    err_abs_x_log: float
    err_rel_Li: float
    err_rel_R: float
    err_rel_x_log: float
    ratio_pi_Li: float
    ratio_pi_R: float
    ratio_pi_x_log: float
    normalized_err_schoenfeld: float
    schoenfeld_bound: float
    psi_exact: float | None = None
    psi_norm_err: float | None = None


@dataclass(frozen=True)
class ConvergenceReport:
    """Conjunto de filas y pendientes empíricas en escala log-log."""

    rows: list[MetricRow]
    loglog_slope_abs_Li: float | None
    loglog_slope_abs_R: float | None
    loglog_slope_abs_x_log: float | None


def build_log_grid(min_x: int, max_x: int, num_points: int) -> list[int]:
    """Genera una malla log-espaciada de enteros crecientes sin duplicados en [min_x, max_x].

    Complejidad: O(num_points).
    Ejemplo:
        >>> grid = build_log_grid(10, 1000, 3)
        >>> grid[0] == 10 and grid[-1] == 1000
        True
    """
    a = validate_positive_limit(min_x, "min_x")
    b = validate_positive_limit(max_x, "max_x")
    if a < 2 or b <= a:
        raise DomainError("Se requiere 2 <= min_x < max_x para la malla logarítmica.")
    if num_points < 2:
        raise DomainError("num_points debe ser >= 2.")
    raw = np.geomspace(float(a), float(b), num=num_points)
    ints = sorted({min(b, max(a, int(round(v)))) for v in raw})
    if ints[-1] != b:
        ints[-1] = b
    if len(ints) < 2:
        ints = [a, b]
    return ints


def _fit_loglog_slope(xs: list[int], ys: list[float]) -> float | None:
    """Ajusta pendiente lineal en log10(y) frente a log10(x) para y > 0."""
    pairs = [
        (math.log10(x), math.log10(abs(y)))
        for x, y in zip(xs, ys)
        if x > 1 and y != 0.0 and math.isfinite(y)
    ]
    if len(pairs) < 2:
        return None
    lx = np.array([p[0] for p in pairs], dtype=np.float64)
    ly = np.array([p[1] for p in pairs], dtype=np.float64)
    slope, _ = np.polyfit(lx, ly, deg=1)
    return float(slope)


def compute_convergence_metrics(
    max_x: int | float,
    num_points: int = 12,
    min_x: int = 100,
    dps: int = 40,
    include_psi_limit: int = 200_000,
    config: ComputeConfig | None = None,
) -> ConvergenceReport:
    """Calcula métricas comparativas entre pi(x) y Li(x), R(x) y x/log(x).

    Complejidad: O(num_points * coste_conteo(max_x)).
    """
    b = validate_positive_limit(max_x, "max_x")
    a = min(min_x, max(2, b // 10))
    if a >= b:
        a = 2
    cfg = ComputeConfig(show_progress=False, quiet=True) if config is None else config
    grid = build_log_grid(a, b, num_points)
    rows: list[MetricRow] = []

    for x in grid:
        if x in KNOWN_PI_VALUES:
            pi_val = KNOWN_PI_VALUES[x]
        else:
            pi_val = count_pi(x, method="auto", config=cfg).pi_value

        li_m = log_integral_li(x, dps=dps)
        Li_m = offset_log_integral_Li(x, dps=dps)
        R_m = riemann_R(x, dps=dps).value
        x_log_m = pnt_approximations(x, dps=dps)["x_over_log"]

        pi_f = float(pi_val)
        li_f = float(li_m)
        Li_f = float(Li_m)
        R_f = float(R_m)
        xl_f = float(x_log_m)

        err_Li = pi_f - Li_f
        err_R = pi_f - R_f
        err_xl = pi_f - xl_f

        denom_pi = max(pi_f, 1.0)
        rel_Li = err_Li / denom_pi
        rel_R = err_R / denom_pi
        rel_xl = err_xl / denom_pi

        rat_Li = pi_f / Li_f if Li_f != 0.0 else float("nan")
        rat_R = pi_f / R_f if R_f != 0.0 else float("nan")
        rat_xl = pi_f / xl_f if xl_f != 0.0 else float("nan")

        sqrt_x_log = math.sqrt(float(x)) * math.log(float(x))
        norm_schoenfeld = abs(pi_f - li_f) / sqrt_x_log

        psi_f: float | None = None
        psi_norm: float | None = None
        if x <= include_psi_limit:
            psi_val = chebyshev_psi_exact(x, dps=dps)
            psi_f = float(psi_val)
            log2_x = math.log(float(x)) ** 2
            psi_norm = abs(psi_f - float(x)) / (math.sqrt(float(x)) * log2_x)

        rows.append(
            MetricRow(
                x=x,
                pi_exact=pi_val,
                Li_x=Li_f,
                li_x=li_f,
                R_x=R_f,
                x_over_log_x=xl_f,
                err_abs_Li=err_Li,
                err_abs_R=err_R,
                err_abs_x_log=err_xl,
                err_rel_Li=rel_Li,
                err_rel_R=rel_R,
                err_rel_x_log=rel_xl,
                ratio_pi_Li=rat_Li,
                ratio_pi_R=rat_R,
                ratio_pi_x_log=rat_xl,
                normalized_err_schoenfeld=norm_schoenfeld,
                schoenfeld_bound=SCHOENFELD_CONSTANT,
                psi_exact=psi_f,
                psi_norm_err=psi_norm,
            )
        )

    xs = [r.x for r in rows]
    slope_Li = _fit_loglog_slope(xs, [r.err_abs_Li for r in rows])
    slope_R = _fit_loglog_slope(xs, [r.err_abs_R for r in rows])
    slope_xl = _fit_loglog_slope(xs, [r.err_abs_x_log for r in rows])

    return ConvergenceReport(
        rows=rows,
        loglog_slope_abs_Li=slope_Li,
        loglog_slope_abs_R=slope_R,
        loglog_slope_abs_x_log=slope_xl,
    )


def export_metrics(
    report: ConvergenceReport,
    csv_path: Path | None = None,
    json_path: Path | None = None,
) -> str:
    """Exporta métricas a CSV/JSON y devuelve una tabla Markdown legible.

    Complejidad: O(len(report.rows)).
    """
    dict_rows = [asdict(r) for r in report.rows]
    if json_path is not None:
        write_json(
            json_path,
            {
                "rows": dict_rows,
                "loglog_slopes": {
                    "abs_pi_minus_Li": report.loglog_slope_abs_Li,
                    "abs_pi_minus_R": report.loglog_slope_abs_R,
                    "abs_pi_minus_x_over_log": report.loglog_slope_abs_x_log,
                },
            },
        )
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        headers = list(dict_rows[0].keys()) if dict_rows else []
        lines = [",".join(headers)]
        for dr in dict_rows:
            lines.append(",".join(str(dr[h]) for h in headers))
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    md_lines = [
        "| x | pi(x) | Li(x) | R(x) | x/log(x) | pi-Li | pi-R | pi/Li | pi/R | |pi-li|/(sqrt(x)log x) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report.rows:
        md_lines.append(
            f"| {r.x} | {r.pi_exact} | {r.Li_x:.2f} | {r.R_x:.2f} | {r.x_over_log_x:.2f} | "
            f"{r.err_abs_Li:.2f} | {r.err_abs_R:.2f} | {r.ratio_pi_Li:.6f} | {r.ratio_pi_R:.6f} | "
            f"{r.normalized_err_schoenfeld:.5f} |"
        )
    return "\n".join(md_lines)