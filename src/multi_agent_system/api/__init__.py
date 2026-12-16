"""FastAPI backend for the release-readiness command center.

This package exposes the existing LangGraph workflow, memory lifecycle and local
execution traces through a small HTTP interface for browser and automation clients.
"""

from .main import create_app

__all__ = ["create_app"]
