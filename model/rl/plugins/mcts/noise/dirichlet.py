"""
Dirichlet noise injected at the MCTS root node.
Encourages exploration by mixing the network's prior with noise.

prior = (1 - epsilon) * prior + epsilon * Dir(alpha)

Effect: prevents MCTS from always following the same paths at the root.
Hypothesis to test: does this matter at low search budgets (< 200)?
"""
import numpy as np
from omegaconf import DictConfig
from model.base_state import Context, Result
from model.rl.plugins.mcts.noise.base import NoisePlugin


class DirichletNoise(NoisePlugin):
    def __init__(self):
        self.alpha = 0.3
        self.epsilon = 0.25
        self._last_entropy = 0.0
        self._applied = False

    def configure(self, cfg: DictConfig) -> None:
        self.alpha = cfg.alpha
        self.epsilon = cfg.epsilon

    def execute(self, context: Context) -> Result:
        """Apply Dirichlet noise to a prior probability vector."""
        prior: np.ndarray = context.extra.get("prior", np.array([]))
        if len(prior) == 0:
            self._applied = False
            return Result(value=prior)

        noise = np.random.dirichlet([self.alpha] * len(prior))
        noisy = (1 - self.epsilon) * prior + self.epsilon * noise


        self._last_entropy = float(-np.sum(noise * np.log(noise + 1e-8)))
        self._applied = True

        return Result(value=noisy, meta={"noise": noise})

    def metrics(self) -> dict:
        return {
            "noise.type": "dirichlet",
            "noise.alpha": self.alpha,
            "noise.epsilon": self.epsilon,
            "noise.entropy": self._last_entropy,
            "noise.applied": int(self._applied),
        }
