"""
observation/tracking/ui.py — Python 3.14 compatible MLflow UI launcher.

importlib.abc.Traversable was removed in Python 3.14.
MLflow 3.14.0 still imports it in mlflow.assistant.skill_installer.
This module patches the venv file once, then delegates to the mlflow CLI.

Usage (run from project root with venv active):
    python observation/tracking/ui.py
    python observation/tracking/ui.py --port 5001
    python observation/tracking/ui.py --host 0.0.0.0 --port 5001

The UI will be available at http://127.0.0.1:5000 by default.
All experiment data is stored in mlruns/ (or sqlite:///mlflow.db).
"""
from __future__ import annotations

import importlib.abc
import importlib.resources.abc
import sys
from pathlib import Path


def _patch_venv_if_needed() -> None:
    """
    Replace `from importlib.abc import Traversable` with
    `from importlib.resources.abc import Traversable` in the installed
    MLflow skill_installer module, if not already patched.
    """
    try:
        import mlflow
        mlflow_root = Path(mlflow.__file__).parent
        target = mlflow_root / "assistant" / "skill_installer.py"

        if not target.exists():
            return

        old = "from importlib.abc import Traversable"
        new = "from importlib.resources.abc import Traversable  # patched for Python 3.14"

        text = target.read_text()
        if old in text:
            target.write_text(text.replace(old, new))
            print(f"[mlflow/ui.py] Patched {target}")
    except Exception as e:
        print(f"[mlflow/ui.py] Could not auto-patch venv: {e}")


def main() -> None:
    _patch_venv_if_needed()

    from mlflow.cli import cli

    defaults = ["ui", "--backend-store-uri", "sqlite:///mlflow.db"]
    extra    = sys.argv[1:]   

    sys.argv = ["mlflow"] + defaults + extra
    cli(standalone_mode=True)


if __name__ == "__main__":
    main()
