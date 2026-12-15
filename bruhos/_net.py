"""Small network helpers shared by brains and bodies."""

from __future__ import annotations

import ipaddress
from urllib.parse import urlsplit


def validate_port(port: object, name: str = "port") -> int:
    """Return ``port`` if it is a bindable/connectable TCP port, else raise ValueError.

    Port 0 is rejected: for a configured dashboard/bridge it means an ephemeral
    or unconnectable endpoint, not the port the operator asked for. ``bool`` is
    rejected even though it is an ``int`` subclass (``True`` would bind port 1).
    """
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError(f"{name} must be an integer in 1..65535, got {port!r}")
    return port


def is_loopback(host: str | None) -> bool:
    host = (host or "").strip("[]").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def require_secure(url: str, what: str, allow_insecure: bool = False) -> None:
    """Refuse to send a credential over plain http/ws to anything but this machine."""
    u = urlsplit(url)
    if u.scheme in ("http", "ws") and not is_loopback(u.hostname) and not allow_insecure:
        raise ValueError(f"refusing to send {what} in cleartext to {u.scheme}://{u.hostname}; use "
                         f"{'https' if u.scheme == 'http' else 'wss'}, a loopback address or an SSH tunnel "
                         "(or set allow_insecure=True if this network is trusted)")
