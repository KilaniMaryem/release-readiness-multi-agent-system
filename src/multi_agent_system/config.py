"""Environment-based application configuration.

The module keeps machine-specific paths and credentials outside source code. It is
shared by the LLM adapter, logging setup and later application components.
"""

from dataclasses import dataclass
from os import getenv


@dataclass(frozen=True, slots=True)
class Settings:
    """Store runtime settings loaded from environment variables.

    Attributes:
        ollama_base_url: Base URL of the local Ollama HTTP API.
        ollama_model: Ollama model identifier used for text inference.
        ollama_timeout_seconds: Maximum seconds allowed for one model request.
        log_level: Minimum structured logging level.
    """

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.1:latest"
    ollama_timeout_seconds: float = 120.0
    log_level: str = "INFO"


def get_settings() -> Settings:
    """Load settings from environment variables and apply safe defaults.

    Returns:
        Settings: An immutable application configuration instance.

    Raises:
        ValueError: If the Ollama timeout is not a positive number.
    """
    timeout = float(getenv("OLLAMA_TIMEOUT_SECONDS", "120"))
    if timeout <= 0:
        raise ValueError("OLLAMA_TIMEOUT_SECONDS must be greater than zero")

    return Settings(
        ollama_base_url=getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        ollama_model=getenv("OLLAMA_MODEL", "llama3.1:latest"),
        ollama_timeout_seconds=timeout,
        log_level=getenv("LOG_LEVEL", "INFO").upper(),
    )
