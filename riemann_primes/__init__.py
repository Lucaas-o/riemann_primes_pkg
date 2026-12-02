"""Paquete científico para cribas de primos, conteo exacto y análisis de pi(x)."""

from riemann_primes.config import ComputeConfig, PlotConfig, ZerosConfig
from riemann_primes.exceptions import (
    ConfigurationError,
    DomainError,
    ExternalToolError,
    PrecisionError,
    RiemannPrimesError,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ComputeConfig",
    "PlotConfig",
    "ZerosConfig",
    "RiemannPrimesError",
    "ConfigurationError",
    "DomainError",
    "ExternalToolError",
    "PrecisionError",
]