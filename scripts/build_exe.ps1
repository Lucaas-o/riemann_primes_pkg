# Compila un ejecutable ligero en Windows con PyInstaller (solo dependencias base).
$ErrorActionPreference = "Stop"

py -m pip show pyinstaller *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Instalando pyinstaller..."
    py -m pip install pyinstaller
}

py -m PyInstaller `
    --onefile `
    --name riemann-primes `
    --clean `
    --exclude-module numba `
    --exclude-module llvmlite `
    --exclude-module scipy `
    --exclude-module sympy `
    --exclude-module pytest `
    --exclude-module IPython `
    --exclude-module jupyter `
    --exclude-module tkinter `
    riemann_primes/__main__.py

Write-Host "Ejecutable generado en: dist\riemann-primes.exe"
