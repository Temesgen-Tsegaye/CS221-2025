# cs221-2025

Python project managed with [uv](https://docs.astral.sh/uv/).

## Setup

```bash
uv sync
```

This creates `.venv` and installs all dependencies from `pyproject.toml` / `uv.lock`.

## Run

```bash
uv run main.py
```

## Dependency management

```bash
uv add <package>          # add a runtime dependency
uv add --dev <package>    # add a development dependency
uv remove <package>       # remove a dependency
uv sync                   # sync the environment with the lockfile
```
