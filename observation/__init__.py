"""
observation/
─────────────────────────────────────────────────────────────────────────────
Everything the researcher needs to watch the training process.

    mlflow/
        logger.py      — MLflowLogger: single place for all mlflow.log_* calls
        metrics.py     — Metric key constants and naming conventions
        ui.py          — Launch the MLflow UI (Python 3.14 compatible)

    stockfish_eval.py  — Benchmark model against Stockfish engine
"""
from observation.tracking.logger import MLflowLogger

__all__ = ["MLflowLogger"]
