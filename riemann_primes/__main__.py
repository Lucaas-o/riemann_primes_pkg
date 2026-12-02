"""Punto de entrada para ejecutar `python -m riemann_primes`."""

import multiprocessing

from riemann_primes.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())