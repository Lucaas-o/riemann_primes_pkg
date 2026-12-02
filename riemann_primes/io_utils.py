"""Utilidades de E/S, progreso determinista, medición de recursos y detección opcional."""

from dataclasses import dataclass
import importlib.util
import json
import logging
from pathlib import Path
import shutil
import sys
import time
import tracemalloc
from typing import Any

from riemann_primes.exceptions import ConfigurationError

try:
    import psutil  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    psutil = None

try:
    from tqdm import tqdm  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    tqdm = None


@dataclass(frozen=True)
class OptionalCapabilities:
    """Disponibilidad de dependencias opcionales en el entorno actual."""

    numba: bool
    scipy: bool
    psutil: bool
    tqdm: bool
    sympy: bool
    primecount_bin: str | None


def detect_optional_capabilities() -> OptionalCapabilities:
    """Detecta dependencias opcionales sin lanzar errores si faltan.

    Complejidad: O(1) en tiempo y espacio.
    Ejemplo:
        >>> caps = detect_optional_capabilities()
        >>> isinstance(caps.numba, bool)
        True
    """
    return OptionalCapabilities(
        numba=importlib.util.find_spec("numba") is not None,
        scipy=importlib.util.find_spec("scipy") is not None,
        psutil=psutil is not None,
        tqdm=tqdm is not None,
        sympy=importlib.util.find_spec("sympy") is not None,
        primecount_bin=shutil.which("primecount"),
    )


def configure_logging(quiet: bool = False) -> logging.Logger:
    """Configura el logger del paquete sin duplicar handlers.

    Complejidad: O(1).
    Ejemplo:
        >>> log = configure_logging(quiet=True)
        >>> log.name
        'riemann_primes'
    """
    logger = logging.getLogger("riemann_primes")
    logger.setLevel(logging.WARNING if quiet else logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        formatter = logging.Formatter("[%(levelname)s] %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    return logger


class ProgressReporter:
    """Reporta porcentaje y ETA en operaciones que superen `min_seconds`."""

    def __init__(
        self,
        total: int,
        desc: str = "Progreso",
        enabled: bool = True,
        min_seconds: float = 2.0,
    ) -> None:
        self.total = max(1, total)
        self.desc = desc
        self.enabled = enabled
        self.min_seconds = min_seconds
        self.start_time = time.perf_counter()
        self.last_report = self.start_time
        self.current = 0
        self._bar = None
        if enabled and tqdm is not None and self.total > 1:
            self._bar = tqdm(total=self.total, desc=self.desc, leave=False)

    def update(self, step: int = 1) -> None:
        """Avanza el contador y muestra porcentaje/ETA si procede.

        Complejidad: O(1).
        """
        self.current = min(self.total, self.current + step)
        if not self.enabled:
            return
        if self._bar is not None:
            self._bar.update(step)
            return
        now = time.perf_counter()
        elapsed = now - self.start_time
        if elapsed < self.min_seconds or (now - self.last_report) < 1.0:
            return
        self.last_report = now
        pct = 100.0 * self.current / self.total
        rate = self.current / max(elapsed, 1e-9)
        rem = max(0.0, (self.total - self.current) / max(rate, 1e-9))
        sys.stderr.write(f"\r{self.desc}: {pct:5.1f}% | ETA: {rem:6.1f}s")
        sys.stderr.flush()

    def close(self) -> None:
        """Cierra la barra o limpia la línea de progreso."""
        if self._bar is not None:
            self._bar.close()
            self._bar = None
        elif self.enabled and (time.perf_counter() - self.start_time) >= self.min_seconds:
            sys.stderr.write("\n")
            sys.stderr.flush()


class ResourceMonitor:
    """Mide tiempo real (`perf_counter`) y pico de memoria (`tracemalloc` / `psutil`)."""

    def __init__(self) -> None:
        self.elapsed_s: float = 0.0
        self.peak_ram_bytes: int = 0
        self._t0: float = 0.0
        self._started_tracemalloc: bool = False

    def __enter__(self) -> "ResourceMonitor":
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            self._started_tracemalloc = True
        else:
            tracemalloc.reset_peak()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.elapsed_s = time.perf_counter() - self._t0
        _, traced_peak = tracemalloc.get_traced_memory()
        rss_peak = 0
        if psutil is not None:
            try:
                rss_peak = int(psutil.Process().memory_info().rss)
            except Exception:  # pragma: no cover
                rss_peak = 0
        self.peak_ram_bytes = max(int(traced_peak), rss_peak)
        if self._started_tracemalloc and tracemalloc.is_tracing():
            tracemalloc.stop()


def ensure_parent_dir(path: Path) -> None:
    """Crea el directorio padre si no existe."""
    if str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Any) -> None:
    """Escribe un archivo JSON de forma determinista."""
    ensure_parent_dir(path)
    if path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def read_json(path: Path) -> Any:
    """Lee un archivo JSON."""
    if not path.exists():
        raise ConfigurationError(f"No existe el archivo JSON: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)