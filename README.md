# riemann_primes

Paquete científico reproducible en **Python 3.11+** para cribas segmentadas de números primos, conteo exacto $\pi(N)$ sin listar primos, evaluación de alta precisión con `mpmath` de funciones analíticas relacionadas con $\zeta(s)$ y visualización con `matplotlib`. Sin interfaz web, React ni Supabase.

## Aclaración matemática previa

- La **hipótesis de Riemann (RH)** trata sobre los ceros no triviales de $\zeta(s)$ (conjetura: ${Re}(\rho) = 1/2$); no es un generador de primos.
- Los cocientes $\pi(x)/{Li}(x)$, $\pi(x)/R(x)$ y $\pi(x)/(x/\ln x)$ tienden a $1$ cuando $x \to \infty$ (Teorema de los Números Primos).
- Las diferencias absolutas como $\pi(x) - {Li}(x)$ **no** convergen a $0$: oscilan y cambian de signo infinitas veces (Littlewood, 1914; primer cambio de signo por debajo de $\sim 1.4 \times 10^{316}$).
- Comprobar cotas consistentes con la RH (como la de Schoenfeld para $x \ge 2657$) **no prueba ni refuta** la RH.

## Instalación paso a paso (Linux / macOS / Windows)

```bash
python3.11 -m venv .venv
source .venv/bin/activate        # En Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Dependencias opcionales (con fallback automático si faltan):

```bash
pip install -r requirements-optional.txt
```

Si desea acelerar conteos grandes con el binario externo `primecount`, instálelo en su sistema (`PATH`) y se detectará automáticamente (`--method primecount` o `--method auto` para $N \ge 10^7$).

## Comandos y ejemplos reales

1. **Contar primos con criba segmentada (modo `count-only`, memoria acotada)**:

   ```bash
   python -m riemann_primes sieve --limit 1e7 --count-only
   ```

   _Tiempo esperado: ~0.05–0.3 s | RAM esperada: < 30 MB._

2. **Criba segmentada volcándola a archivo binario por bloques**:

   ```bash
   python -m riemann_primes sieve --limit 1e6 --segment-size 524288 --out outputs/primes_1e6.bin
   ```

   _Tiempo esperado: ~0.03–0.15 s | RAM esperada: < 25 MB | Disco: ~628 KB._

3. **Conteo exacto $\pi(N)$ con Lucy–Hedgehog y verificación**:

   ```bash
   python -m riemann_primes count --limit 1e6 --method lucy --verify
   ```

   _Tiempo esperado: ~0.05–0.25 s | RAM esperada: < 25 MB._

4. **Conteo exacto $\pi(N)$ con Meissel–Lehmer en $10^8$**:

   ```bash
   python -m riemann_primes count --limit 1e8 --method lehmer --verify
   ```

   _Tiempo esperado: ~0.5–3 s | RAM esperada: < 100 MB._

5. **Conteo con motor externo `primecount` (si está instalado)**:

   ```bash
   python -m riemann_primes count --limit 1e10 --method primecount --verify
   ```

   _Tiempo esperado: < 1 s (binario C++) | RAM esperada: < 50 MB._

6. **Análisis de convergencia y exportación CSV/JSON**:

   ```bash
   python -m riemann_primes analyze --limit 1e7 --points 12 --dps 40 --csv outputs/metrics.csv --json outputs/metrics.json
   ```

   _Tiempo esperado: ~1–4 s | RAM esperada: < 80 MB._

7. **Generar las 8 figuras en $N = 10^7$ (modo interactivo rápido)**:

   ```bash
   python -m riemann_primes plot --limit 1e7 --zeros 100 --dps 35 --outdir outputs --dpi 180 --all
   ```

   _Tiempo esperado: ~5–25 s (dependiendo de ceros cacheados) | RAM esperada: < 150 MB._

8. **Calcular y cachear los primeros 100 ceros no triviales de $\zeta(s)$**:

   ```bash
   python -m riemann_primes zeros --count 100 --dps 40 --cache outputs/zeta_zeros_cache.json
   ```

   _Tiempo esperado: ~5–30 s en la primera ejecución; < 0.05 s desde caché | RAM esperada: < 60 MB._

9. **Benchmark empírico en varios límites**:

   ```bash
   python -m riemann_primes bench --limits 1e4,1e5,1e6 --methods sieve_count,lucy --repeat 2
   ```

   _Tiempo esperado: ~0.2–1.5 s | RAM esperada: < 50 MB._

10. **Ejecutar tests rápidos y excluir `@pytest.mark.slow`**:

    ```bash
    pytest -m "not slow"
    ```

    _Tiempo esperado: ~2–8 s | RAM esperada: < 100 MB._

11. **Ejecutar suite completa incluyendo tests lentos**:

    ```bash
    pytest
    ```

    _Tiempo esperado: ~15–90 s | RAM esperada: < 250 MB._

12. **Modo ambicioso de referencia ($N = 10^{12}$, `count-only`)**:

    ```bash
    python -m riemann_primes count --limit 1e12 --method auto --no-progress
    ```

    _Advertencia de duración_: en Python puro (Meissel–Lehmer sin `primecount`) puede tardar **horas** y consumir varios GB de RAM; con `primecount` instalado en C++ suele completarse en pocos segundos. No se recomienda listar ni materializar $10^{12}$ primos.

13. **Localizar ceros en la línea crítica con $Z(t)$ de Riemann–Siegel**:

    ```bash
    python -m riemann_primes siegel --t-min 1000 --t-max 1015 --step 0.1
    ```

    _Tiempo esperado: < 0.2 s | RAM esperada: < 40 MB._

14. **Analizar brechas entre primos y cota heurística de Cramér**:

    ```bash
    python -m riemann_primes gaps --limit 1e7
    ```

    _Tiempo esperado: ~0.5–2 s | RAM esperada: < 40 MB._

15. **Carrera de primos de Chebyshev ($\pi(x; 4, 3)$ vs $\pi(x; 4, 1)$)**:
    ```bash
    python -m riemann_primes race --limit 1e6
    ```
    _Tiempo esperado: ~0.1–0.4 s | RAM esperada: < 30 MB._

## Compilación de ejecutable ligero en Windows

Puede generar un ejecutable independiente `dist\riemann-primes.exe` (empaquetando solo las dependencias base `numpy`, `matplotlib` y `mpmath`) mediante:

```powershell
.\scripts\build_exe.ps1
```

## Tabla de complejidad temporal y espacial

| Función / Módulo                              | Complejidad temporal            | Complejidad espacial | Notas                                                                 |
| :-------------------------------------------- | :------------------------------ | :------------------- | :-------------------------------------------------------------------- |
| `iter_primes` / `run_sieve`                   | $O(N \log\log N)$               | $O(\sqrt{N} + B)$    | Bitset empaquetado mod 30 + `numba` opcional; $B$ = bytes de segmento |
| `count_pi_lucy`                               | $O(N^{3/4})$                    | $O(\sqrt{N})$        | DP vectorizada con NumPy                                              |
| `count_pi_meissel_lehmer`                     | $\sim O(N^{2/3}/\log N)$        | $O(N^{1/2})$         | Con `phi(x, a)` y memoización                                         |
| `nth_prime`                                   | $O(\log(n\log n)\cdot T_{\pi})$ | $O(\sqrt{p_n})$      | Búsqueda binaria sobre $\pi(x)$                                       |
| `log_integral_li` / `offset_log_integral_Li`  | $O(M(d))$                       | $O(d)$               | $d$ = `dps` en `mpmath`                                               |
| `riemann_R`                                   | $O(T \cdot M(d))$               | $O(d)$               | $T$ términos de la serie de Gram                                      |
| `chebyshev_psi_exact`                         | $O(x \log\log x)$               | $O(x)$               | Para $x$ moderado                                                     |
| `explicit_psi_formula`                        | $O(K \cdot M(d))$               | $O(K + d)$           | $K$ ceros no triviales                                                |
| `riemann_siegel_Z_fast`                       | $O(\sqrt{t})$                   | $O(\sqrt{t})$        | Fórmula asintótica de Riemann–Siegel ($t \ge 50$)                     |
| `analyze_prime_gaps` / `chebyshev_prime_race` | $O(N \log\log N)$               | $O(\sqrt{N} + B)$    | Streaming sobre `iter_primes`                                         |

## Límites de memoria y tiempo

- **Materialización en RAM (`mode='collect'`)**: limitada por defecto mediante `max_materialize = 50_000_000` para evitar agotamiento de memoria. Para límites superiores se utiliza automáticamente el modo de conteo (`count-only`) o volcado secuencial a disco (`mode='dump'`).
- **Rango práctico en Python puro / NumPy**:
  - Criba segmentada (`count-only` o `dump`): viable hasta $10^9$–$10^{10}$ con memoria constante $O(\sqrt{N} + B)$.
  - Conteo exacto $\pi(N)$: Lucy–Hedgehog resulta ágil hasta $\sim 10^9$; Meissel–Lehmer extiende el rango práctico hasta $\sim 10^{10}$–$10^{11}$. Para $N \ge 10^{12}$ se recomienda el motor externo `primecount` en C++.

## Glosario

- **$\pi(x)$**: función contadora de primos; número de primos $p \le x$.
- **$\operatorname{li}(x)$ y $\operatorname{Li}(x)$**: integral logarítmica $\operatorname{li}(x) = \int_0^x \frac{dt}{\ln t}$ (en valor principal para $x > 1$, igual a $\operatorname{Ei}(\ln x)$) y $\operatorname{Li}(x) = \operatorname{li}(x) - \operatorname{li}(2)$ (convención usada aquí para $\operatorname{Li}$).
- **$R(x)$**: función contador de Riemann $R(x) = \sum_{n=1}^{\infty} \frac{\mu(n)}{n}\operatorname{li}(x^{1/n})$.
- **$\zeta(s)$**: función zeta de Riemann para $s \in \mathbb{C}$, prolongada analíticamente a $\mathbb{C}\setminus\{1\}$.
- **$\rho$**: cero no trivial de $\zeta(s)$ en la franja crítica $0 < \operatorname{Re}(\rho) < 1$.
- **$\psi(x)$**: segunda función de Chebyshev $\psi(x) = \sum_{p^k \le x} \ln p$.
- **RH**: hipótesis de Riemann; todo cero no trivial de $\zeta(s)$ satisface $\operatorname{Re}(\rho) = 1/2$.

## Bibliografía

- Riemann, B. (1859). _Über die Anzahl der Primzahlen unter einer gegebenen Grösse_.
- Littlewood, J. E. (1914). _Sur la distribution des nombres premiers_. Comptes Rendus.
- Schoenfeld, L. (1976). _Sharper bounds for the Chebyshev functions $\theta(x)$ and $\psi(x)$. II_. Mathematics of Computation.
- Meissel, E. / Lehmer, D. H. (1959). _On the number of primes less than a given limit_. Mathematics of Computation.
- Lagarias, J. C., Miller, V. S., & Odlyzko, A. M. (1985). _Computing $\pi(x)$: The Meissel–Lehmer method_. Mathematics of Computation.
- Deléglise, M., & Rivat, J. (1996). _Computing $\pi(x)$: The Meissel, Lehmer, Lagarias, Miller, Odlyzko method_. Mathematics of Computation.
- Gourdon, X. (2001). _Computation of zeros of the zeta function_.
- Walisch, K. _primecount_: [https://github.com/kimwalisch/primecount](https://github.com/kimwalisch/primecount).

## Documentación adicional y licencia

- Desarrollo de fórmulas y convenciones: [docs/formulas.md](docs/formulas.md).
- Licencia: MIT ([LICENSE](LICENSE)).
