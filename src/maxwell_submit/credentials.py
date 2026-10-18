"""Redacted API credential handling (`ApiKey`) for maxwell_submit."""

from __future__ import annotations

import os


class ApiKey:
    """Secret credential wrapper that never exposes its value in str/repr/format."""

    __slots__ = ("_secret",)

    def __init__(self, secret: str) -> None:
        if not isinstance(secret, str):
            raise TypeError("ApiKey secret must be a string.")
        self._secret = secret

    def expose(self) -> str:
        """Explicitly return the underlying secret string for auth headers."""
        return self._secret

    def reveal(self) -> str:
        """Alias for expose()."""
        return self._secret

    def __bool__(self) -> bool:
        return bool(self._secret)

    def __repr__(self) -> str:
        return "ApiKey(<redacted>)"

    def __str__(self) -> str:
        return "<redacted>"

    def __format__(self, format_spec: str) -> str:
        return "<redacted>"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ApiKey):
            return self._secret == other._secret
        return False

    def __hash__(self) -> int:
        return hash(self._secret)


PROVIDER_ENV_VARS: dict[str, tuple[str, ...]] = {
    "ibm": ("IBM_QUANTUM_TOKEN", "IBM_QUANTUM_INSTANCE"),
    "ibm_rest": ("IBM_QUANTUM_TOKEN", "IBM_QUANTUM_INSTANCE"),
    "aws_braket": ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION"),
    "braket": ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION"),
    "azure_quantum": ("AZURE_QUANTUM_CONNECTION_STRING",),
    "azure": ("AZURE_QUANTUM_CONNECTION_STRING",),
    "google": ("GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_PROJECT"),
    "aqt": ("AQT_TOKEN",),
    "alicebob": ("ALICEBOB_API_KEY",),
}


def resolve_credentials(provider: str) -> dict[str, ApiKey]:
    """Load credentials for `provider` from environment variables as redacted ApiKeys."""
    env_names = PROVIDER_ENV_VARS.get(provider.lower(), ())
    creds: dict[str, ApiKey] = {}
    for var in env_names:
        val = os.environ.get(var, "")
        if val:
            creds[var] = ApiKey(val)
    return creds


def resolve_api_key(provider: str, required: bool = False) -> ApiKey | None:
    """Resolve the primary API key for `provider` from environment variables."""
    env_names = PROVIDER_ENV_VARS.get(provider.lower(), ())
    for var in env_names:
        val = os.environ.get(var, "")
        if val:
            return ApiKey(val)
    if required:
        expected = ", ".join(env_names) if env_names else f"{provider.upper()}_API_KEY"
        raise RuntimeError(
            f"Missing cloud API credentials for provider '{provider}'. "
            f"Expected environment variable(s): {expected}"
        )
    return None
