"""Generación de figuras científicas en matplotlib con paleta accesible en español."""

from dataclasses import dataclass
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np

from riemann_primes.analytic import (
    chebyshev_psi_exact,
    explicit_psi_formula,
    log_integral_li,
    offset_log_integral_Li,
    riemann_R,
)
from riemann_primes.bench import BenchmarkRecord, run_benchmarks
from riemann_primes.config import ComputeConfig, PlotConfig, ZerosConfig, validate_positive_limit
from riemann_primes.counting import KNOWN_PI_VALUES, count_pi
from riemann_primes.metrics import SCHOENFELD_CONSTANT, build_log_grid, compute_convergence_metrics
from riemann_primes.sieves import primes_in_range
from riemann_primes.zeros import get_zeta_zeros

matplotlib.use("Agg")

# Paleta Okabe-Ito amigable para personas con daltonismo.
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#1A1A1A",
}

FIGURE_CAPTIONS: dict[str, str] = {
    "01_pi_vs_approx.png": (
        "Muestra pi(x) frente a Li(x), R(x) y x/log(x) en escala logarítmica; "
        "NO demuestra que pi(x) - Li(x) tienda a cero."
    ),
    "02_zoom_small.png": (
        "Muestra los saltos discretos (+1 en cada primo) de pi(x) en un rango pequeño; "
        "NO representa el comportamiento asintótico ni la hipótesis de Riemann."
    ),
    "03_absolute_error.png": (
        "Muestra las diferencias absolutas pi(x)-Li(x) y pi(x)-R(x) en el rango evaluado; "
        "NO muestra el cambio de signo de Littlewood (que ocurre a escalas astronómicas)."
    ),
    "04_ratios_to_one.png": (
        "Muestra la convergencia de los cocientes pi/Li, pi/R y pi/(x/log x) hacia 1; "
        "NO implica que el error absoluto disminuya ni prueba la RH."
    ),
    "05_normalized_error.png": (
        "Muestra |pi(x)-li(x)|/(sqrt(x)log x) junto a la cota de Schoenfeld 1/(8*pi); "
        "NO demuestra la hipótesis de Riemann (solo verifica consistencia en x finitos)."
    ),
    "06_explicit_formula.png": (
        "Muestra cómo la fórmula explícita truncada aproxima psi(x) al aumentar K ceros; "
        "NO reproduce saltos infinitos exactos con un K finito (fenómeno de Gibbs)."
    ),
    "07_zeros_critical_line.png": (
        "Muestra los primeros K ceros no triviales sobre Re(s)=1/2 y |zeta(1/2+it)|; "
        "NO demuestra que todos los ceros no triviales tengan parte real 1/2."
    ),
    "08_benchmark_scaling.png": (
        "Muestra el escalado empírico de tiempo y memoria en log-log para los límites medidos; "
        "NO predice con certeza extrapolaciones a escalas donde intervienen otros cuellos de botella."
    ),
}


@dataclass(frozen=True)
class GeneratedPlots:
    """Rutas de las figuras generadas."""

    files: list[Path]


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_fig(fig: plt.Figure, outdir: Path, name: str, cfg: PlotConfig) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    png_path = outdir / name
    fig.savefig(png_path, dpi=cfg.dpi, bbox_inches="tight")
    if cfg.save_svg:
        fig.savefig(outdir / name.replace(".png", ".svg"), bbox_inches="tight")
    plt.close(fig)
    return png_path


def plot_01_pi_vs_approx(
    limit: int, cfg: PlotConfig, compute_cfg: ComputeConfig, dps: int = 35
) -> Path:
    """01_pi_vs_approx.png: pi(x) escalonada vs Li(x), R(x), x/log(x)."""
    grid = build_log_grid(10, limit, 14)
    pis, Lis, Rs, xls = [], [], [], []
    for x in grid:
        pi_v = KNOWN_PI_VALUES[x] if x in KNOWN_PI_VALUES else count_pi(x, "auto", compute_cfg).pi_value
        pis.append(pi_v)
        Lis.append(float(offset_log_integral_Li(x, dps=dps)))
        Rs.append(float(riemann_R(x, dps=dps).value))
        xls.append(float(x) / math.log(float(x)))

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.step(grid, pis, where="post", label="π(x) exacta", color=PALETTE["black"], linewidth=2.0)
    ax.plot(grid, Lis, "--", label="Li(x) = li(x) - li(2)", color=PALETTE["blue"], linewidth=1.8)
    ax.plot(grid, Rs, "-.", label="R(x) de Riemann", color=PALETTE["green"], linewidth=1.8)
    ax.plot(grid, xls, ":", label="x / ln(x)", color=PALETTE["orange"], linewidth=2.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("x (escala logarítmica)")
    ax.set_ylabel("Cantidad de primos / aproximación (escala log)")
    ax.set_title(f"Comparación de π(x) y aproximaciones clásicas hasta x = {limit:.0e}")
    ax.legend(loc="upper left")
    return _save_fig(fig, cfg.outdir, "01_pi_vs_approx.png", cfg)


def plot_02_zoom_small(cfg: PlotConfig, compute_cfg: ComputeConfig, dps: int = 30) -> Path:
    """02_zoom_small.png: zoom lineal en x pequeño para observar escalones de pi(x)."""
    max_x = 60
    primes = set(primes_in_range(2, max_x, compute_cfg))
    xs = list(range(1, max_x + 1))
    pis: list[int] = []
    cur = 0
    for v in xs:
        if v in primes:
            cur += 1
        pis.append(cur)

    li_vals = [float(offset_log_integral_Li(v, dps=dps)) if v > 1 else 0.0 for v in xs]
    r_vals = [float(riemann_R(v, dps=dps).value) if v > 1 else 0.0 for v in xs]

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.step(xs, pis, where="post", label="π(x) escalonada", color=PALETTE["black"], linewidth=2.0)
    ax.plot(xs[1:], li_vals[1:], "--", label="Li(x)", color=PALETTE["blue"], linewidth=1.6)
    ax.plot(xs[1:], r_vals[1:], "-.", label="R(x)", color=PALETTE["green"], linewidth=1.6)
    ax.set_xlabel("x (escala lineal)")
    ax.set_ylabel("Valor")
    ax.set_title("Detalle en rango pequeño (1 ≤ x ≤ 60): escalones discretos de π(x)")
    ax.legend(loc="upper left")
    return _save_fig(fig, cfg.outdir, "02_zoom_small.png", cfg)


def plot_03_absolute_error(
    limit: int, cfg: PlotConfig, compute_cfg: ComputeConfig, dps: int = 35
) -> Path:
    """03_absolute_error.png: diferencias absolutas pi(x) - Li(x) y pi(x) - R(x)."""
    rep = compute_convergence_metrics(limit, num_points=12, min_x=100, dps=dps, config=compute_cfg)
    xs = [r.x for r in rep.rows]
    err_li = [r.err_abs_Li for r in rep.rows]
    err_r = [r.err_abs_R for r in rep.rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.8), sharex=True)
    ax1.plot(xs, err_li, "o-", color=PALETTE["vermilion"], label="π(x) - Li(x)")
    ax1.axhline(0.0, color=PALETTE["black"], linestyle=":", linewidth=1.0)
    ax1.set_xscale("log")
    ax1.set_xlabel("x")
    ax1.set_ylabel("Diferencia absoluta (π - Li)")
    ax1.set_title("Error absoluto π(x) - Li(x)")
    ax1.legend()

    ax2.plot(xs, err_r, "s-", color=PALETTE["green"], label="π(x) - R(x)")
    ax2.axhline(0.0, color=PALETTE["black"], linestyle=":", linewidth=1.0)
    ax2.set_xscale("log")
    ax2.set_xlabel("x")
    ax2.set_ylabel("Diferencia absoluta (π - R)")
    ax2.set_title("Error absoluto π(x) - R(x)")
    ax2.legend()

    fig.suptitle("Diferencias absolutas (no tienden a 0 al crecer x)", y=1.02)
    return _save_fig(fig, cfg.outdir, "03_absolute_error.png", cfg)


def plot_04_ratios_to_one(
    limit: int, cfg: PlotConfig, compute_cfg: ComputeConfig, dps: int = 35
) -> Path:
    """04_ratios_to_one.png: cocientes pi/Li, pi/R y pi/(x/log x) con banda +-1%."""
    rep = compute_convergence_metrics(limit, num_points=12, min_x=100, dps=dps, config=compute_cfg)
    xs = [r.x for r in rep.rows]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.axhspan(0.99, 1.01, color=PALETTE["sky"], alpha=0.18, label="Banda ±1% alrededor de 1")
    ax.axhline(1.0, color=PALETTE["black"], linestyle="--", linewidth=1.2, label="Límite asintótico = 1")
    ax.plot(xs, [r.ratio_pi_Li for r in rep.rows], "o-", color=PALETTE["blue"], label="π(x) / Li(x)")
    ax.plot(xs, [r.ratio_pi_R for r in rep.rows], "s-", color=PALETTE["green"], label="π(x) / R(x)")
    ax.plot(
        xs,
        [r.ratio_pi_x_log for r in rep.rows],
        "^--",
        color=PALETTE["orange"],
        label="π(x) / (x / ln x)",
    )
    ax.set_xscale("log")
    ax.set_xlabel("x (escala logarítmica)")
    ax.set_ylabel("Cociente de aproximación")
    ax.set_title("Convergencia de los cocientes hacia 1 (Teorema de los Números Primos)")
    ax.legend(loc="lower right")
    return _save_fig(fig, cfg.outdir, "04_ratios_to_one.png", cfg)


def plot_05_normalized_error(
    limit: int, cfg: PlotConfig, compute_cfg: ComputeConfig, dps: int = 35
) -> Path:
    """05_normalized_error.png: |pi(x)-li(x)|/(sqrt(x)*log(x)) y cota de Schoenfeld."""
    rep = compute_convergence_metrics(limit, num_points=12, min_x=100, dps=dps, config=compute_cfg)
    xs = [r.x for r in rep.rows]
    norm_vals = [r.normalized_err_schoenfeld for r in rep.rows]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(
        xs,
        norm_vals,
        "o-",
        color=PALETTE["purple"],
        label="|π(x) - li(x)| / (√x · ln x)",
    )
    ax.axhline(
        SCHOENFELD_CONSTANT,
        color=PALETTE["vermilion"],
        linestyle="--",
        linewidth=1.5,
        label=f"Cota de Schoenfeld bajo RH: 1/(8π) ≈ {SCHOENFELD_CONSTANT:.4f}",
    )
    ax.set_xscale("log")
    ax.set_xlabel("x (escala logarítmica)")
    ax.set_ylabel("Error normalizado")
    ax.set_title("Error normalizado frente a la cota de Schoenfeld (consistencia, no prueba)")
    ax.text(
        0.03,
        0.85,
        "Estar por debajo de 1/(8π) es consistente con la RH,\npero no demuestra la RH para todo x.",
        transform=ax.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )
    ax.legend(loc="lower left")
    return _save_fig(fig, cfg.outdir, "05_normalized_error.png", cfg)


def plot_06_explicit_formula(cfg: PlotConfig, zeros_count: int = 200, dps: int = 35) -> Path:
    """06_explicit_formula.png: psi(x) exacta vs fórmula explícita con K = 10, 50, 200 ceros."""
    k_max = max(200, zeros_count)
    z_cfg = ZerosConfig(dps=dps, cache_path=cfg.outdir / "zeta_zeros_cache.json")
    zeros = get_zeta_zeros(k_max, z_cfg, show_progress=False)

    xs = list(range(10, 251, 5))
    psi_exact = [float(chebyshev_psi_exact(x, dps=dps)) for x in xs]
    k_levels = sorted({10, 50, min(200, k_max)})

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.step(xs, psi_exact, where="post", label="ψ(x) exacta", color=PALETTE["black"], linewidth=2.0)
    colors_k = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"]]
    for k_val, col in zip(k_levels, colors_k):
        approx_k = [
            float(explicit_psi_formula(x, num_zeros=k_val, zeros=zeros, zeros_config=z_cfg))
            for x in xs
        ]
        ax.plot(xs, approx_k, "--", color=col, linewidth=1.4, label=f"Fórmula explícita (K={k_val})")

    ax.set_xlabel("x")
    ax.set_ylabel("ψ(x)")
    ax.set_title("Función de Chebyshev ψ(x) y fórmula explícita truncada")
    ax.legend(loc="upper left")
    return _save_fig(fig, cfg.outdir, "06_explicit_formula.png", cfg)


def plot_07_zeros_critical_line(cfg: PlotConfig, zeros_count: int = 25, dps: int = 35) -> Path:
    """07_zeros_critical_line.png: primeros K ceros sobre Re(s)=1/2 y |zeta(1/2+it)|."""
    k_show = max(5, min(zeros_count, 60))
    z_cfg = ZerosConfig(dps=dps, cache_path=cfg.outdir / "zeta_zeros_cache.json")
    zeros = get_zeta_zeros(k_show, z_cfg, show_progress=False)
    gammas = [float(mp.im(z)) for z in zeros]
    indices = list(range(1, len(gammas) + 1))

    t_grid = np.linspace(0.0, max(gammas[-1] + 2.0, 20.0), 220)
    old_dps = mp.mp.dps
    mp.mp.dps = dps
    try:
        zeta_abs = [float(abs(mp.zeta(mp.mpc(mp.mpf("0.5"), mp.mpf(float(t)))))) for t in t_grid]
    finally:
        mp.mp.dps = old_dps

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.8))
    ax1.scatter(indices, gammas, color=PALETTE["blue"], s=28, label="Im(ρ_k) con Re(ρ_k)=1/2")
    ax1.set_xlabel("Índice k del cero no trivial")
    ax1.set_ylabel("Parte imaginaria γ_k (t > 0)")
    ax1.set_title(f"Primeros {len(gammas)} ceros en línea crítica Re(s)=1/2")
    ax1.legend()

    ax2.plot(t_grid, zeta_abs, color=PALETTE["vermilion"], linewidth=1.4, label="|ζ(1/2 + i·t)|")
    ax2.scatter(gammas, [0.0] * len(gammas), color=PALETTE["black"], s=22, zorder=4, label="Ceros γ_k")
    ax2.set_xlabel("t (en s = 1/2 + i·t)")
    ax2.set_ylabel("|ζ(1/2 + i·t)|")
    ax2.set_title("Módulo de ζ en la línea crítica")
    ax2.legend()

    return _save_fig(fig, cfg.outdir, "07_zeros_critical_line.png", cfg)


def plot_08_benchmark_scaling(
    limit: int, cfg: PlotConfig, compute_cfg: ComputeConfig
) -> Path:
    """08_benchmark_scaling.png: tiempo y memoria vs N en log-log con exponente ajustado."""
    bench_max = min(limit, 1_000_000)
    bench_limits = [v for v in (10_000, 50_000, 200_000, bench_max) if v <= bench_max]
    if len(bench_limits) < 2:
        bench_limits = [10_000, max(20_000, bench_max)]

    records: list[BenchmarkRecord] = run_benchmarks(
        limits=bench_limits,
        methods=("sieve_count", "lucy"),
        repeat=1,
        config=ComputeConfig(
            segment_bytes=compute_cfg.segment_bytes,
            workers=1,
            use_fast=compute_cfg.use_fast,
            show_progress=False,
            quiet=True,
            max_materialize=compute_cfg.max_materialize,
        ),
    )
    lucy_recs = [r for r in records if r.method == "lucy"]
    xs = np.array([r.limit for r in lucy_recs], dtype=np.float64)
    ts = np.array([max(r.elapsed_s, 1e-6) for r in lucy_recs], dtype=np.float64)
    mbs = np.array([max(r.peak_ram_mb, 1e-3) for r in lucy_recs], dtype=np.float64)

    slope_t, _ = np.polyfit(np.log10(xs), np.log10(ts), deg=1)
    slope_m, _ = np.polyfit(np.log10(xs), np.log10(mbs), deg=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.8))
    ax1.loglog(xs, ts, "o-", color=PALETTE["blue"], label=f"Lucy tiempo (pendiente ≈ {slope_t:.2f})")
    ax1.set_xlabel("N (escala log)")
    ax1.set_ylabel("Tiempo real (s, escala log)")
    ax1.set_title("Escalado temporal medido")
    ax1.legend()

    ax2.loglog(xs, mbs, "s-", color=PALETTE["green"], label=f"Pico RAM (pendiente ≈ {slope_m:.2f})")
    ax2.set_xlabel("N (escala log)")
    ax2.set_ylabel("Memoria pico (MB, escala log)")
    ax2.set_title("Escalado de memoria medido")
    ax2.legend()

    return _save_fig(fig, cfg.outdir, "08_benchmark_scaling.png", cfg)


def make_all_plots(
    limit: int | float = 10_000_000,
    zeros_count: int = 200,
    dps: int = 35,
    plot_config: PlotConfig | None = None,
    compute_config: ComputeConfig | None = None,
) -> GeneratedPlots:
    """Genera todas las figuras requeridas en `plot_config.outdir`.

    Complejidad: depende del límite `limit` y `zeros_count`.
    Ejemplo:
        >>> res = make_all_plots(limit=10000, zeros_count=10, dps=25, plot_config=PlotConfig(outdir=Path("/tmp/p_out")))
        >>> len(res.files)
        8
    """
    n = validate_positive_limit(limit, "limit")
    if n < 100:
        n = 100
    p_cfg = plot_config or PlotConfig()
    c_cfg = compute_config or ComputeConfig(show_progress=False, quiet=True)
    _setup_style()

    generated = [
        plot_01_pi_vs_approx(n, p_cfg, c_cfg, dps=dps),
        plot_02_zoom_small(p_cfg, c_cfg, dps=dps),
        plot_03_absolute_error(n, p_cfg, c_cfg, dps=dps),
        plot_04_ratios_to_one(n, p_cfg, c_cfg, dps=dps),
        plot_05_normalized_error(n, p_cfg, c_cfg, dps=dps),
        plot_06_explicit_formula(p_cfg, zeros_count=zeros_count, dps=dps),
        plot_07_zeros_critical_line(p_cfg, zeros_count=min(zeros_count, 30), dps=dps),
        plot_08_benchmark_scaling(n, p_cfg, c_cfg),
    ]
    return GeneratedPlots(files=generated)