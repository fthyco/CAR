import pytest
from unittest import mock
from observation.tracking.logger import MLflowLogger
from model.base_state import Plugin

class DummyPlugin(Plugin):
    def __init__(self, metrics_dict):
        self._metrics = metrics_dict

    def configure(self, cfg):
        pass

    def execute(self, ctx):
        pass

    def metrics(self):
        return self._metrics

class TestMLflowLogger:
    def test_init_and_register(self):
        p1 = DummyPlugin({"loss": 1.0})
        logger = MLflowLogger([p1], step_offset=5)
        assert len(logger.plugins) == 1
        assert logger.step == 5

        p2 = DummyPlugin({"acc": 0.9})
        logger.register(p2)
        assert len(logger.plugins) == 2

    @mock.patch('observation.tracking.logger.mlflow')
    def test_log_step(self, mock_mlflow):
        p1 = DummyPlugin({"loss": 1.0, "name": "dummy"})
        p2 = DummyPlugin({"acc": 0.9, "is_valid": True})
        logger = MLflowLogger([p1, p2], step_offset=0)

        res = logger.log_step(extra={"extra_metric": 42})
        assert res["loss"] == 1.0
        assert res["name"] == "dummy"
        assert res["acc"] == 0.9
        assert res["is_valid"] is True
        assert res["extra_metric"] == 42

        mock_mlflow.log_metrics.assert_called_once()
        args, kwargs = mock_mlflow.log_metrics.call_args
        numeric_dict = args[0]
        assert "loss" in numeric_dict
        assert "acc" in numeric_dict
        assert "extra_metric" in numeric_dict
        assert "name" not in numeric_dict
        assert "is_valid" in numeric_dict
        assert numeric_dict["is_valid"] == 1.0

        assert logger.step == 1

    @mock.patch('observation.tracking.logger.mlflow')
    def test_log_params(self, mock_mlflow):
        logger = MLflowLogger([])
        logger.log_params({"param1": "value1"})
        mock_mlflow.log_params.assert_called_once_with({"param1": "value1"})

    @mock.patch('observation.tracking.logger.mlflow')
    def test_log_artifact(self, mock_mlflow):
        logger = MLflowLogger([])
        logger.log_artifact("test.txt")
        mock_mlflow.log_artifact.assert_called_once_with("test.txt")
