"""Obtención, validación y caché en JSON de ceros no triviales de zeta(s)."""

from pathlib import Path
import time

import mpmath as mp

from riemann_primes.config import ZerosConfig
from riemann_primes.exceptions import DomainError, PrecisionError
from riemann_primes.io_utils import ProgressReporter, read_json, write_json

KNOWN_FIRST_ZERO_IMAG = "14.134725141734693790457251983562470270784257115699"


def get_zeta_zeros(
    count: int,
    config: ZerosConfig | None = None,
    show_progress: bool = True,
) -> list[mp.mpc]:
    """Devuelve los primeros `count` ceros no triviales rho_k = 1/2 + i*t_k (t_k > 0).

    Usa caché en JSON si existe y tiene suficientes ceros calculados con precisión
    compatible; en caso contrario computa con `mpmath.zetazero(k)` y guarda.
    Complejidad: O(count) llamadas a zetazero (coste creciente con la altura t_k).
    Ejemplo:
        >>> z = get_zeta_zeros(1, ZerosConfig(dps=30, cache_path=Path("/tmp/z_test.json")), show_progress=False)
        >>> abs(mp.re(z[0]) - mp.mpf("0.5")) < mp.mpf("1e-25")
        True
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise DomainError("El número de ceros 'count' debe ser un entero >= 1.")
    cfg = config or ZerosConfig()
    old_dps = mp.mp.dps
    mp.mp.dps = cfg.dps

    try:
        cached_im: list[str] = []
        if cfg.cache_path.exists():
            try:
                raw = read_json(cfg.cache_path)
                if isinstance(raw, dict) and isinstance(raw.get("imaginary_parts"), list):
                    cached_im = [str(item) for item in raw["imaginary_parts"]]
            except Exception:
                cached_im = []

        zeros_im: list[mp.mpf] = [mp.mpf(s) for s in cached_im[:count]]
        missing_start = len(zeros_im) + 1
        if missing_start <= count:
            progress = ProgressReporter(
                total=count - len(zeros_im),
                desc="Ceros de zeta(s)",
                enabled=show_progress,
            )
            t0 = time.perf_counter()
            for k in range(missing_start, count + 1):
                z_k = mp.zetazero(k)
                t_k = mp.im(z_k)
                zeros_im.append(t_k)
                progress.update(1)
            progress.close()
            all_strings = [mp.nstr(t, cfg.dps + 5) for t in zeros_im]
            if len(cached_im) > len(all_strings):
                all_strings.extend(cached_im[len(all_strings) :])
            write_json(
                cfg.cache_path,
                {
                    "dps": cfg.dps,
                    "count": len(all_strings),
                    "imaginary_parts": all_strings,
                },
            )
            _ = time.perf_counter() - t0

        half = mp.mpf("0.5")
        return [mp.mpc(half, t_val) for t_val in zeros_im[:count]]
    except Exception as exc:
        if isinstance(exc, (DomainError, PrecisionError)):
            raise
        raise PrecisionError(f"Error calculando ceros de zeta: {exc}") from exc
    finally:
        mp.mp.dps = old_dps