"""Minimal framework-independent ReAct agent implementation.

This package supplies tool registration, structured action parsing and bounded
reasoning-acting loops before framework-based orchestration is introduced.
"""

from .engine import ReActEngine, ReActResult, ReActStep
from .tools import ToolRegistry, ToolSpec

__all__ = ["ReActEngine", "ReActResult", "ReActStep", "ToolRegistry", "ToolSpec"]
