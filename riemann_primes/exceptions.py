"""Excepciones personalizadas del paquete riemann_primes."""


class RiemannPrimesError(Exception):
    """Excepción base para errores del dominio científico y de ejecución."""


class DomainError(RiemannPrimesError):
    """Error cuando una entrada está fuera del dominio matemático válido."""


class ConfigurationError(RiemannPrimesError):
    """Error en parámetros de configuración, límites o recursos."""


class PrecisionError(RiemannPrimesError):
    """Error cuando la precisión numérica solicitada es insuficiente o inválida."""


class ExternalToolError(RiemannPrimesError):
    """Error al invocar o localizar una herramienta externa opcional (p. ej. primecount)."""