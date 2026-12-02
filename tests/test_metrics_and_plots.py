"""Pruebas de métricas, exportación y generación de las 8 figuras matplotlib."""

from pathlib import Path
import pytest

from riemann_primes.config import ComputeConfig, PlotConfig
from riemann_primes.metrics import SCHOENFELD_CONSTANT, compute_convergence_metrics, export_metrics
from riemann_primes.plots import make_all_plots


def test_metrics_and_export(tmp_path: Path, fast_compute_config: ComputeConfig) -> None:
    """Verifica cálculo de métricas, cota de Schoenfeld y exportación CSV/JSON."""
    rep = compute_convergence_metrics(
        max_x=10_000,
        num_points=6,
        min_x=100,
        dps=30,
        config=fast_compute_config,
    )
    assert len(rep.rows) >= 2
    assert all(abs(r.schoenfeld_bound - SCHOENFELD_CONSTANT) < 1e-12 for r in rep.rows)
    assert rep.rows[-1].ratio_pi_Li > 0.95

    csv_p = tmp_path / "metrics.csv"
    json_p = tmp_path / "metrics.json"
    md = export_metrics(rep, csv_path=csv_p, json_path=json_p)
    assert "| x |" in md
    assert csv_p.exists() and csv_p.stat().st_size > 0
    assert json_p.exists() and json_p.stat().st_size > 0


@pytest.mark.slow
def test_make_all_plots_generates_eight_pngs(
    tmp_plot_config: PlotConfig, fast_compute_config: ComputeConfig
) -> None:
    """Genera las 8 figuras y verifica que existan como archivos PNG no vacíos."""
    res = make_all_plots(
        limit=10_000,
        zeros_count=12,
        dps=25,
        plot_config=tmp_plot_config,
        compute_config=fast_compute_config,
    )
    expected_names = [
        "01_pi_vs_approx.png",
        "02_zoom_small.png",
        "03_absolute_error.png",
        "04_ratios_to_one.png",
        "05_normalized_error.png",
        "06_explicit_formula.png",
        "07_zeros_critical_line.png",
        "08_benchmark_scaling.png",
    ]
    assert [p.name for p in res.files] == expected_names
    for p in res.files:
        assert p.exists() and p.stat().st_size > 1000