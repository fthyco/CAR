import pytest
from unittest import mock

from observation.transition.controller import TransitionController
from observation.transition.policy import CapacityUtilizationPolicy

class TestCapacityUtilizationPolicy:
    def test_is_sl_complete(self):
        policy = CapacityUtilizationPolicy(target_cu=0.8, target_mrr=0.5, stopping_patience=3, stopping_delta=0.01)

        is_comp, cu = policy.is_sl_complete(0.9, 1.0, 0.5)
        assert cu == pytest.approx((0.9 - 0.5) / (1.0 - 0.5))
        assert is_comp == (cu >= 0.8)

    def test_is_rl_complete(self):
        policy = CapacityUtilizationPolicy(target_cu=0.8, target_mrr=0.5, stopping_patience=3, stopping_delta=0.01)

        is_comp, reason, metrics = policy.is_rl_complete(current_rl_score=0.75, sl_score=0.7, ceiling_score=0.8, baseline_score=0.5)

        assert "transition/mrr" in metrics
        assert metrics["transition/mrr"] == pytest.approx((0.75 - 0.7) / (0.8 - 0.7))


        for _ in range(3):
            is_comp, reason, metrics = policy.is_rl_complete(current_rl_score=0.75, sl_score=0.7, ceiling_score=0.8, baseline_score=0.5)

        assert is_comp is True
        assert "Plateau detected" in reason

class TestTransitionController:
    @mock.patch('observation.evaluation.stockfish.evaluate_vs_stockfish')
    def test_initialization_and_ceiling(self, mock_eval):
        mock_eval.return_value = {"score": 0.9}
        with mock.patch('os.path.exists', return_value=True):
            ctrl = TransitionController(target_cu=0.8, target_mrr=0.5, stopping_patience=3, stopping_delta=0.01, brm_model_path="dummy.pt")
            assert ctrl.ceiling_score == 0.9

    @mock.patch('observation.transition.controller.mlflow')
    def test_update_sl(self, mock_mlflow):
        ctrl = TransitionController(target_cu=0.8, target_mrr=0.5, stopping_patience=3, stopping_delta=0.01, ceiling_score=1.0)
        is_complete = ctrl.update_sl(0.9)
        assert is_complete is True
        assert ctrl.current_cu == 0.8

    @mock.patch('observation.transition.controller.mlflow')
    def test_finalize_sl(self, mock_mlflow):
        ctrl = TransitionController(target_cu=0.8, target_mrr=0.5, stopping_patience=3, stopping_delta=0.01, ceiling_score=1.0)
        ctrl.finalize_sl(0.9)
        assert ctrl.transition_timestamp is not None
        assert ctrl.sl_score == 0.9

    @mock.patch('observation.transition.controller.mlflow')
    def test_update_rl(self, mock_mlflow):
        ctrl = TransitionController(target_cu=0.8, target_mrr=0.5, stopping_patience=1, stopping_delta=0.01, ceiling_score=1.0)
        ctrl.sl_score = 0.8

        is_complete = ctrl.update_rl(0.9) 
        assert is_complete is False 

        is_complete = ctrl.update_rl(0.9) 
        assert is_complete is True

    def test_metadata(self):
        ctrl = TransitionController(target_cu=0.8, target_mrr=0.5, stopping_patience=3, stopping_delta=0.01, ceiling_score=1.0)
        meta = ctrl.get_metadata()
        assert meta["ceiling_score"] == 1.0

        ctrl.load_metadata({"ceiling_score": 0.95, "sl_score": 0.85, "baseline_depth": 3})
        assert ctrl.ceiling_score == 0.95
        assert ctrl.sl_score == 0.85
