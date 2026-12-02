"""Interfaz de línea de comandos (CLI) con argparse."""

import argparse
from pathlib import Path
import sys
from typing import Sequence

from riemann_primes.bench import format_benchmark_table, run_benchmarks
from riemann_primes.config import ComputeConfig, PlotConfig, ZerosConfig, validate_positive_limit
from riemann_primes.counting import KNOWN_PI_VALUES, count_pi
from riemann_primes.exceptions import RiemannPrimesError
from riemann_primes.io_utils import configure_logging, detect_optional_capabilities
from riemann_primes.metrics import compute_convergence_metrics, export_metrics
from riemann_primes.plots import make_all_plots
from riemann_primes.prime_analysis import analyze_prime_gaps, chebyshev_prime_race
from riemann_primes.riemann_siegel import find_zeros_by_sign_change
from riemann_primes.sieves import run_sieve
from riemann_primes.zeros import get_zeta_zeros


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--quiet", action="store_true", help="Reduce mensajes informativos.")
    parser.add_argument("--no-progress", action="store_true", help="Desactiva barras/ETA.")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Solicita aceleración opcional si está disponible (fallback automático).",
    )


def _build_compute_config(args: argparse.Namespace) -> ComputeConfig:
    segment_bytes = getattr(args, "segment_size", 512 * 1024)
    workers = getattr(args, "workers", 1)
    return ComputeConfig(
        segment_bytes=segment_bytes,
        workers=workers,
        use_fast=bool(getattr(args, "fast", False)),
        show_progress=not bool(getattr(args, "no_progress", False)),
        quiet=bool(getattr(args, "quiet", False)),
    )


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser principal de subcomandos."""
    parser = argparse.ArgumentParser(
        prog="riemann_primes",
        description="Cribas de primos, conteo exacto pi(N), analítica de zeta y visualización.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # sieve
    p_sieve = sub.add_parser("sieve", help="Ejecuta criba segmentada hasta N.")
    p_sieve.add_argument("--limit", type=float, required=True, help="Límite superior N.")
    p_sieve.add_argument(
        "--segment-size",
        type=int,
        default=512 * 1024,
        help="Tamaño de segmento en bytes (por defecto 524288 = 512 KiB).",
    )
    p_sieve.add_argument("--count-only", action="store_true", help="Solo cuenta sin listar.")
    p_sieve.add_argument("--out", type=Path, default=None, help="Ruta para volcar primos en binario.")
    p_sieve.add_argument("--workers", type=int, default=1, help="Número de procesos para conteo.")
    _add_common_flags(p_sieve)

    # count
    p_count = sub.add_parser("count", help="Calcula pi(N) exacto sin listar primos.")
    p_count.add_argument("--limit", type=float, required=True, help="Límite superior N.")
    p_count.add_argument(
        "--method",
        choices=["lucy", "lehmer", "auto", "primecount"],
        default="auto",
        help="Algoritmo de conteo.",
    )
    p_count.add_argument("--verify", action="store_true", help="Verifica contra valores conocidos.")
    _add_common_flags(p_count)

    # analyze
    p_analyze = sub.add_parser("analyze", help="Calcula métricas de convergencia para pi(x).")
    p_analyze.add_argument("--limit", type=float, required=True, help="Límite superior N.")
    p_analyze.add_argument("--points", type=int, default=12, help="Cantidad de puntos en malla log.")
    p_analyze.add_argument("--dps", type=int, default=40, help="Dígitos decimales en mpmath.")
    p_analyze.add_argument("--csv", type=Path, default=None, help="Exportar métricas a CSV.")
    p_analyze.add_argument("--json", type=Path, default=None, help="Exportar métricas a JSON.")
    _add_common_flags(p_analyze)

    # plot
    p_plot = sub.add_parser("plot", help="Genera figuras matplotlib en outputs/.")
    p_plot.add_argument("--limit", type=float, default=10_000_000, help="Límite N para las gráficas.")
    p_plot.add_argument("--zeros", type=int, default=200, help="Número de ceros no triviales K.")
    p_plot.add_argument("--dps", type=int, default=35, help="Precisión decimal mpmath.")
    p_plot.add_argument("--outdir", type=Path, default=Path("outputs"), help="Directorio de salida.")
    p_plot.add_argument("--dpi", type=int, default=180, help="Resolución PNG (dpi).")
    p_plot.add_argument("--svg", action="store_true", help="Guarda también copias SVG.")
    p_plot.add_argument("--all", action="store_true", help="Genera el conjunto completo de figuras.")
    _add_common_flags(p_plot)

    # zeros
    p_zeros = sub.add_parser("zeros", help="Calcula y cachea ceros no triviales de zeta(s).")
    p_zeros.add_argument("--count", type=int, required=True, help="Cantidad K de ceros.")
    p_zeros.add_argument("--dps", type=int, default=40, help="Precisión decimal mpmath.")
    p_zeros.add_argument(
        "--cache",
        type=Path,
        default=Path("outputs/zeta_zeros_cache.json"),
        help="Archivo JSON de caché.",
    )
    _add_common_flags(p_zeros)

    # bench
    p_bench = sub.add_parser("bench", help="Mide tiempo y memoria en varios límites.")
    p_bench.add_argument(
        "--limits",
        type=str,
        default="1e4,1e5,1e6",
        help="Lista separada por comas, p. ej. 1e6,1e7,1e8.",
    )
    p_bench.add_argument(
        "--methods",
        type=str,
        default="sieve_count,lucy",
        help="Métodos separados por comas: sieve_count,lucy,lehmer,primecount.",
    )
    p_bench.add_argument("--repeat", type=int, default=1, help="Repeticiones por caso.")
    _add_common_flags(p_bench)

    # test
    p_test = sub.add_parser("test", help="Ejecuta la suite de pruebas con pytest.")
    p_test.add_argument(
        "--include-slow",
        action="store_true",
        help="Incluye pruebas marcadas como @pytest.mark.slow.",
    )
    _add_common_flags(p_test)

    # siegel
    p_siegel = sub.add_parser("siegel", help="Localiza ceros con la función Z(t) de Riemann-Siegel.")
    p_siegel.add_argument("--t-min", type=float, default=10.0, help="Inicio del intervalo t.")
    p_siegel.add_argument("--t-max", type=float, default=50.0, help="Fin del intervalo t.")
    p_siegel.add_argument("--step", type=float, default=0.25, help="Paso de barrido en t.")
    p_siegel.add_argument("--exact", action="store_true", help="Usa mpmath exacto en vez de la fórmula rápida.")
    _add_common_flags(p_siegel)

    # gaps
    p_gaps = sub.add_parser("gaps", help="Analiza brechas entre primos y cota de Cramér.")
    p_gaps.add_argument("--limit", type=float, required=True, help="Límite superior N.")
    _add_common_flags(p_gaps)

    # race
    p_race = sub.add_parser("race", help="Evalúa la carrera de primos de Chebyshev mod q.")
    p_race.add_argument("--limit", type=float, required=True, help="Límite superior N.")
    p_race.add_argument("--modulus", type=int, default=4, help="Módulo q (por defecto 4).")
    p_race.add_argument("--r1", type=int, default=1, help="Primer residuo (por defecto 1).")
    p_race.add_argument("--r2", type=int, default=3, help="Segundo residuo (por defecto 3).")
    _add_common_flags(p_race)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Ejecuta el subcomando solicitado y devuelve código de salida."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logger = configure_logging(quiet=bool(getattr(args, "quiet", False)))
    caps = detect_optional_capabilities()

    try:
        if args.command == "sieve":
            n = validate_positive_limit(args.limit, "limit")
            if n >= 10**11 and not args.count_only and args.out is None:
                logger.warning(
                    "N=%d es muy grande para listar en memoria; se fuerza modo count-only.", n
                )
                mode = "count"
            elif args.count_only or args.out is None:
                mode = "count"
            else:
                mode = "dump"
            cfg = _build_compute_config(args)
            summary, _ = run_sieve(n, mode=mode, out_path=args.out, config=cfg)
            print(
                f"sieve limit={summary.limit} count={summary.count} "
                f"elapsed_s={summary.elapsed_s:.4f} workers={summary.workers_used}"
                + (f" out={summary.output_path}" if summary.output_path else "")
            )
            return 0

        if args.command == "count":
            n = validate_positive_limit(args.limit, "limit")
            cfg = _build_compute_config(args)
            if args.fast and not caps.numba and args.method != "primecount":
                logger.info("numba no instalado; usando implementación NumPy/Python estándar.")
            res = count_pi(n, method=args.method, config=cfg)
            engine_tag = " [motor externo]" if res.is_external_engine else ""
            msg = (
                f"pi({res.limit}) = {res.pi_value} "
                f"(method={res.method}{engine_tag}, elapsed_s={res.elapsed_s:.4f})"
            )
            if args.verify and n in KNOWN_PI_VALUES:
                expected = KNOWN_PI_VALUES[n]
                ok = res.pi_value == expected
                msg += f" | verify={'OK' if ok else f'FAIL (esperado {expected})'}"
                print(msg)
                return 0 if ok else 1
            print(msg)
            return 0

        if args.command == "analyze":
            n = validate_positive_limit(args.limit, "limit")
            cfg = _build_compute_config(args)
            rep = compute_convergence_metrics(
                max_x=n,
                num_points=args.points,
                dps=args.dps,
                config=cfg,
            )
            table_md = export_metrics(rep, csv_path=args.csv, json_path=args.json)
            print(table_md)
            return 0

        if args.command == "plot":
            n = validate_positive_limit(args.limit, "limit")
            p_cfg = PlotConfig(outdir=args.outdir, dpi=args.dpi, save_svg=args.svg)
            c_cfg = _build_compute_config(args)
            out_res = make_all_plots(
                limit=n,
                zeros_count=args.zeros,
                dps=args.dps,
                plot_config=p_cfg,
                compute_config=c_cfg,
            )
            print(f"Generadas {len(out_res.files)} figuras en {p_cfg.outdir}")
            return 0

        if args.command == "zeros":
            z_cfg = ZerosConfig(dps=args.dps, cache_path=args.cache)
            zeros = get_zeta_zeros(
                args.count,
                config=z_cfg,
                show_progress=not bool(args.no_progress) and not bool(args.quiet),
            )
            print(f"Ceros disponibles en caché ({args.cache}): {len(zeros)} (dps={args.dps})")
            return 0

        if args.command == "bench":
            limits = [float(item.strip()) for item in args.limits.split(",") if item.strip()]
            methods = [item.strip() for item in args.methods.split(",") if item.strip()]
            cfg = _build_compute_config(args)
            recs = run_benchmarks(limits=limits, methods=methods, repeat=args.repeat, config=cfg)
            print(format_benchmark_table(recs))
            return 0

        if args.command == "test":
            import pytest  # type: ignore[import-not-found]

            pytest_args = ["tests"]
            if not args.include_slow:
                pytest_args.extend(["-m", "not slow"])
            return int(pytest.main(pytest_args))

        if args.command == "siegel":
            zeros = find_zeros_by_sign_change(
                t_min=args.t_min,
                t_max=args.t_max,
                step=args.step,
                fast=not bool(args.exact),
            )
            print(f"Ceros detectados en [{args.t_min}, {args.t_max}]: {len(zeros)}")
            for idx, z in enumerate(zeros, start=1):
                print(f"  #{idx}: t = {z.t:.10f} (Z(t) = {z.z_value:+.3e})")
            return 0

        if args.command == "gaps":
            cfg = _build_compute_config(args)
            rep = analyze_prime_gaps(args.limit, config=cfg)
            print(
                f"Brechas hasta N={rep.limit}: pi(N)={rep.prime_count}, "
                f"brecha_max={rep.max_gap} ({rep.max_gap_pair[0]}->{rep.max_gap_pair[1]}), "
                f"media={rep.mean_gap:.4f} (ln N={rep.log_limit:.4f}), "
                f"gemelos={rep.twin_primes}, max_cramer={rep.max_cramer_ratio:.4f}"
            )
            return 0

        if args.command == "race":
            cfg = _build_compute_config(args)
            rep = chebyshev_prime_race(
                args.limit,
                modulus=args.modulus,
                residue_1=args.r1,
                residue_2=args.r2,
                config=cfg,
            )
            print(
                f"Carrera mod {rep.modulus} hasta N={rep.limit}: "
                f"pi(N;{rep.modulus},{rep.residue_2})={rep.final_count_r2} vs "
                f"pi(N;{rep.modulus},{rep.residue_1})={rep.final_count_r1} | "
                f"liderazgo r={rep.residue_2}: {rep.r2_lead_fraction * 100:.2f}% | "
                f"primer adelantamiento r={rep.residue_1}: {rep.first_r1_lead_x}"
            )
            return 0

        return 1
    except RiemannPrimesError as exc:
        logger.error("%s", exc)
        return 2