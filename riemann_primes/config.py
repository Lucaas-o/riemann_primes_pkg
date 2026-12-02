"""Estructuras de configuración y validación de parámetros."""

from dataclasses import dataclass, field
from pathlib import Path

from riemann_primes.exceptions import ConfigurationError, DomainError, PrecisionError

DEFAULT_SEGMENT_BYTES = 512 * 1024  # 512 KiB, ajustado a caché L2 típica
MAX_SAFE_MATERIALIZE = 50_000_000


def validate_positive_limit(limit: int | float, name: str = "limit") -> int:
    """Valida que un límite superior sea un entero finito >= 0.

    Complejidad: O(1) en tiempo y espacio.
    Ejemplo:
        >>> validate_positive_limit(1e6)
        1000000
    """
    if isinstance(limit, bool) or not isinstance(limit, (int, float)):
        raise DomainError(f"'{name}' debe ser numérico, recibido: {type(limit).__name__}")
    if isinstance(limit, float):
        if limit != limit or limit in (float("inf"), float("-inf")):
            raise DomainError(f"'{name}' debe ser finito, recibido: {limit}")
        if not limit.is_integer():
            raise DomainError(f"'{name}' debe ser entero exacto, recibido: {limit}")
        value = int(limit)
    else:
        value = int(limit)
    if value < 0:
        raise DomainError(f"'{name}' no puede ser negativo, recibido: {value}")
    return value


@dataclass(frozen=True)
class ComputeConfig:
    """Configuración para cribas, conteo y benchmarks."""

    segment_bytes: int = DEFAULT_SEGMENT_BYTES
    workers: int = 1
    use_fast: bool = True
    show_progress: bool = True
    quiet: bool = False
    max_materialize: int = MAX_SAFE_MATERIALIZE

    def __post_init__(self) -> None:
        if self.segment_bytes < 4096:
            raise ConfigurationError("segment_bytes debe ser al menos 4096 bytes.")
        if self.workers < 1:
            raise ConfigurationError("workers debe ser >= 1.")
        if self.max_materialize < 1:
            raise ConfigurationError("max_materialize debe ser >= 1.")


@dataclass(frozen=True)
class ZerosConfig:
    """Configuración de precisión y caché para ceros no triviales de zeta(s)."""

    dps: int = 40
    cache_path: Path = field(default_factory=lambda: Path("outputs/zeta_zeros_cache.json"))

    def __post_init__(self) -> None:
        if self.dps < 15:
            raise PrecisionError("dps debe ser al menos 15 para evitar inestabilidad numérica.")


@dataclass(frozen=True)
class PlotConfig:
    """Configuración de salida gráfica."""

    outdir: Path = field(default_factory=lambda: Path("outputs"))
    dpi: int = 180
    save_svg: bool = False
    language: str = "es"

    def __post_init__(self) -> None:
        if self.dpi < 72 or self.dpi > 600:
            raise ConfigurationError("dpi debe estar en el rango [72, 600].")