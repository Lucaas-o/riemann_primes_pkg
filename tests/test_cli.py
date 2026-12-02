"""Pruebas de subcomandos principales de la CLI."""

from pathlib import Path
from riemann_primes.cli import main


def test_cli_count_and_sieve(capsys) -> None:
    """Verifica subcomandos `count` y `sieve`."""
    rc1 = main(["count", "--limit", "1000", "--method", "lucy", "--verify", "--quiet"])
    out1 = capsys.readouterr().out
    assert rc1 == 0
    assert "168" in out1 and "verify=OK" in out1

    rc2 = main(["sieve", "--limit", "100", "--count-only", "--quiet", "--no-progress"])
    out2 = capsys.readouterr().out
    assert rc2 == 0
    assert "count=25" in out2


def test_cli_analyze_and_zeros(tmp_path: Path, capsys) -> None:
    """Verifica subcomandos `analyze` y `zeros` con rutas temporales."""
    csv_file = tmp_path / "out.csv"
    rc_a = main(
        [
            "analyze",
            "--limit",
            "1000",
            "--points",
            "4",
            "--dps",
            "25",
            "--csv",
            str(csv_file),
            "--quiet",
        ]
    )
    assert rc_a == 0
    assert csv_file.exists()
    _ = capsys.readouterr()

    cache_file = tmp_path / "zeros.json"
    rc_z = main(["zeros", "--count", "2", "--dps", "25", "--cache", str(cache_file), "--quiet"])
    assert rc_z == 0
    assert cache_file.exists()