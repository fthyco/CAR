"""
MLflowLogger — the ONLY place in the codebase that calls mlflow.log_metrics().

Every plugin exposes a metrics() -> dict method.
MLflowLogger collects them all after each step and logs to the active run.

Usage (inside a mlflow.start_run() context):
    logger = MLflowLogger(plugins=[loss_fn, arena_plugin, buffer], step_offset=0)
    ...
    logger.log_step(extra={"selfplay.games_total": 42})
"""
import mlflow
from typing import Dict, List, Optional

from model.base_state import Plugin


class MLflowLogger:
    """
    Aggregates metrics from all registered plugins and logs them to MLflow.

    Args:
        plugins     : List of Plugin instances. Each must implement metrics() -> dict.
        step_offset : Starting step counter (useful when resuming a run).
    """

    def __init__(self, plugins: List[Plugin], step_offset: int = 0):
        self.plugins = plugins
        self.step    = step_offset

    def register(self, plugin: Plugin) -> None:
        """Register an additional plugin at runtime."""
        self.plugins.append(plugin)

    def log_step(self, extra: Optional[Dict] = None) -> Dict:
        """
        Collect metrics from every registered plugin, merge with any extras,
        filter to numeric values only, and log to the active MLflow run.

        Returns the full merged dict (including non-numeric) for inspection.
        """
        metrics: Dict = {}
        for plugin in self.plugins:
            metrics.update(plugin.metrics())

        if extra:
            metrics.update(extra)


        numeric = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}

        if numeric:
            mlflow.log_metrics(numeric, step=self.step)

        self.step += 1
        return metrics

    def log_params(self, params: Dict) -> None:
        """Log key-value hyperparameter dict to MLflow."""
        if params:
            mlflow.log_params(params)

    def log_artifact(self, local_path: str) -> None:
        """Log local artifact file to MLflow."""
        if local_path:
            mlflow.log_artifact(local_path)

import os
import sqlite3
import logging
from pathlib import Path

log = logging.getLogger(__name__)

def prune_mlflow_run_metrics(run_id: str, from_step: int) -> None:
    """
    Deletes/truncates all MLflow logged metrics for run_id where step >= from_step.
    Supports both SQLite database store (mlflow.db) and File-based stores (mlruns, /tmp/mlflow_runs).
    """
    if not run_id or from_step is None:
        return

    log.info(f"[MLflow] Pruning stale metrics for run '{run_id}' where step >= {from_step}...")

    db_paths = ["mlflow.db", "data/mlflow.db"]
    for db_path in db_paths:
        if os.path.exists(db_path):
            try:
                conn = sqlite3.connect(db_path)
                cursor = conn.cursor()
                cursor.execute("DELETE FROM metrics WHERE run_uuid = ? AND step >= ?", (run_id, from_step))
                cursor.execute("DELETE FROM latest_metrics WHERE run_uuid = ? AND step >= ?", (run_id, from_step))
                conn.commit()
                conn.close()
                log.info(f"[MLflow] Cleaned SQLite metrics in {db_path} for step >= {from_step}.")
            except Exception as e:
                log.warning(f"[MLflow] Could not prune SQLite db {db_path}: {e}")

    search_dirs = [Path("mlruns"), Path("/tmp/mlflow_runs")]
    env_uri = os.environ.get("MLFLOW_TRACKING_URI", "").replace("file://", "")
    if env_uri:
        search_dirs.append(Path(env_uri))

    for root in search_dirs:
        if not root.exists() or not root.is_dir():
            continue
        for run_dir in root.glob(f"**/{run_id}/metrics"):
            if run_dir.is_dir():
                for metric_file in run_dir.glob("*"):
                    if metric_file.is_file():
                        try:
                            lines = metric_file.read_text().splitlines()
                            new_lines = []
                            for line in lines:
                                parts = line.strip().split()
                                if len(parts) >= 3:
                                    step_val = int(parts[2])
                                    if step_val < from_step:
                                        new_lines.append(line)
                                else:
                                    new_lines.append(line)
                            metric_file.write_text("\n".join(new_lines) + ("\n" if new_lines else ""))
                        except Exception as e:
                            log.warning(f"[MLflow] Error pruning file {metric_file.name}: {e}")
                log.info(f"[MLflow] Cleaned file store metrics in {run_dir} for step >= {from_step}.")
