# Fórmulas y convenciones matemáticas de `riemann_primes`

## 1. Función contadora de primos $\pi(x)$

$$\pi(x) = \sum_{p \le x} 1$$

donde $p$ recorre los números primos menores o iguales que $x$.

## 2. Integrales logarítmicas $\operatorname{li}(x)$ y $\operatorname{Li}(x)$

Para $x > 1$, la integral logarítmica no desplazada se define en valor principal de Cauchy como:

$$\operatorname{li}(x) = \text{p.v.} \int_0^x \frac{dt}{\ln t} = \operatorname{Ei}(\ln x)$$

y la integral logarítmica desplazada (convención usada en este paquete para $\operatorname{Li}$) es:

$$\operatorname{Li}(x) = \int_2^x \frac{dt}{\ln t} = \operatorname{li}(x) - \operatorname{li}(2)$$

## 3. Función $R(x)$ de Riemann (serie de Gram)

$$R(x) = \sum_{n=1}^{\infty} \frac{\mu(n)}{n} \operatorname{li}(x^{1/n})$$

donde $\mu(n)$ es la función de Möbius y $x^{1/n} = \exp\left(\frac{\ln x}{n}\right)$ se evalúa en aritmética de alta precisión (`mpmath`).

## 4. Función $\psi(x)$ de Chebyshev y fórmula explícita de von Mangoldt

$$\psi(x) = \sum_{p^k \le x} \ln p$$

Para $x > 1$ (no potencia prima, donde $\psi_0(x) = \psi(x)$), la fórmula explícita de von Mangoldt relaciona los primos con los ceros no triviales $\rho = \beta + i\gamma$ de $\zeta(s)$:

$$\psi_0(x) = x - \sum_{\rho} \frac{x^{\rho}}{\rho} - \ln(2\pi) - \frac{1}{2}\ln\left(1 - x^{-2}\right)$$

En este proyecto, cada potencia compleja se calcula en alta precisión mediante:

$$x^{\rho} = \exp(\rho \ln x)$$

sumando por pares conjugados $\rho$ y $\overline{\rho}$ para obtener una aproximación real al truncar en $|\gamma| \le T$.

## 5. Teorema de los Números Primos, cota de Schoenfeld y Littlewood

- **Convergencia de cocientes (PNT)**:
  $$\lim_{x \to \infty} \frac{\pi(x)}{\operatorname{Li}(x)} = \lim_{x \to \infty} \frac{\pi(x)}{R(x)} = \lim_{x \to \infty} \frac{\pi(x)}{x / \ln x} = 1$$
- **Diferencias absolutas**: $\pi(x) - \operatorname{Li}(x)$ **no** converge a $0$; oscila y cambia de signo infinitas veces (Littlewood, 1914).
- **Cota condicional de Schoenfeld (1976)**: bajo la Hipótesis de Riemann, para todo $x \ge 2657$:
  $$|\pi(x) - \operatorname{li}(x)| < \frac{1}{8\pi} \sqrt{x} \ln x$$
  Comprobar esta desigualdad en un rango finito es consistente con la RH, pero **no** la demuestra.
