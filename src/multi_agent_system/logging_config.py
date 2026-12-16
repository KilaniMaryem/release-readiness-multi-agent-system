"""Application logging configuration.

It provides a consistent, local-only logging setup for agent execution, provider calls
and future observability components without introducing an external dependency.
"""

import logging


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return the application logger.

    Args:
        level: Named logging level such as INFO or DEBUG.

    Returns:
        logging.Logger: The configured application logger.

    Raises:
        ValueError: If the logging level name is invalid.
    """
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {level}")

    logger = logging.getLogger("release_readiness")
    logger.setLevel(numeric_level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)

    logger.propagate = False
    return logger
