"""Bootstrap OS certificate trust store for HTTPS behind corporate/AV SSL proxies."""

from __future__ import annotations

_INJECTED = False


def init_ssl() -> bool:
    """Inject OS truststore into Python's ssl module when available (safe no-op on Linux CI)."""
    global _INJECTED
    if _INJECTED:
        return True
    try:
        import truststore  # type: ignore

        truststore.inject_into_ssl()
        _INJECTED = True
        return True
    except Exception:
        return False
