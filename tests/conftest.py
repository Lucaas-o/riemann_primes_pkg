"""Fixtures compartidas para la suite pytest."""

from pathlib import Path
import pytest

from riemann_primes.config import ComputeConfig, PlotConfig, ZerosConfig


@pytest.fixture
def fast_compute_config() -> ComputeConfig:
    """Configuración rápida y silenciosa para tests."""
    return ComputeConfig(segment_bytes=32768, workers=1, show_progress=False, quiet=True)


@pytest.fixture
def tmp_plot_config(tmp_path: Path) -> PlotConfig:
    """Configuración de salida gráfica en directorio temporal."""
    return PlotConfig(outdir=tmp_path / "figs", dpi=120, save_svg=False)


@pytest.fixture
def tmp_zeros_config(tmp_path: Path) -> ZerosConfig:
    """Configuración de ceros con caché temporal."""
    return ZerosConfig(dps=35, cache_path=tmp_path / "zeros_cache.json")