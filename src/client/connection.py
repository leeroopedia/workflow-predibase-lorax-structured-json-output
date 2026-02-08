"""
Client connection factories for LoRAX servers.

Provides helper functions to create configured clients for both the native
LoRAX Python client and the OpenAI-compatible API.
"""

import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)


def create_lorax_client(
    base_url: str = "http://localhost:3000",
    timeout: int = 120,
    headers: Optional[Dict[str, str]] = None,
):
    """Create a LoRAX Python client instance.

    Args:
        base_url: LoRAX server URL (e.g., ``http://localhost:3000``).
        timeout: Request timeout in seconds.
        headers: Optional additional HTTP headers.

    Returns:
        A ``lorax.Client`` instance connected to the server.

    Raises:
        ImportError: If the ``lorax`` package is not installed.
    """
    try:
        from lorax import Client
    except ImportError:
        raise ImportError(
            "The 'lorax-client' package is required. "
            "Install it with: pip install lorax-client"
        )

    logger.info("Creating LoRAX client for %s (timeout=%ds)", base_url, timeout)
    return Client(base_url=base_url, timeout=timeout, headers=headers)


def create_openai_client(
    base_url: str = "http://localhost:3000/v1",
    api_key: str = "unused",
):
    """Create an OpenAI-compatible client pointing at a LoRAX server.

    The LoRAX server exposes an OpenAI-compatible ``/v1/chat/completions``
    endpoint. Any valid string can be used as the API key when the server
    does not enforce authentication.

    Args:
        base_url: LoRAX server URL with ``/v1`` suffix.
        api_key: API key string (any value if auth is not configured).

    Returns:
        An ``openai.OpenAI`` client instance.

    Raises:
        ImportError: If the ``openai`` package is not installed.
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError(
            "The 'openai' package is required. "
            "Install it with: pip install openai"
        )

    logger.info("Creating OpenAI-compatible client for %s", base_url)
    return OpenAI(base_url=base_url, api_key=api_key)
