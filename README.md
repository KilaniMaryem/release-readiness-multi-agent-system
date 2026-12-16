# Release-readiness Command Center

A local, production-oriented multi-agent system that analyzes repository, test and operational evidence to support release-readiness decisions.

## Overview

The system combines a LangGraph supervisor, specialized repository/test/risk/documentation agents, a bounded ReAct tool loop and MCP tools for repository evidence. It provides SQLite-backed session memory, human approval boundaries, prompt-injection screening, JSON-lines tracing and deterministic evaluation.

A FastAPI backend exposes assessment and session operations, while a Streamlit interface provides structured evidence entry and an approve, review or reject recommendation.

## Development setup

The project uses Python 3.11 or newer and a local virtual environment.

```powershell
& .\.venv\Scripts\python.exe -m pip install -e ".[test]"
& .\.venv\Scripts\python.exe -m pytest -q

# Start the API
& .\.venv\Scripts\python.exe -m uvicorn multi_agent_system.api.main:app --reload

# Start the interface in a second terminal
& .\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

## Configuration

Machine-independent runtime settings are loaded from environment variables. Copy `.env.example` as a reference and set variables in your shell; do not commit `.env` files.
