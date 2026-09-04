"""
Gaussian noise at the MCTS root. Alternative to Dirichlet.
Hypothesis: Gaussian noise may produce different exploration patterns
because it is not constrained to sum to 1 before mixing.
"""
import numpy as np
from omegaconf import DictConfig
from model.base_state import Context, Result
from model.rl.plugins.mcts.noise.base import NoisePlugin


class GaussianNoise(NoisePlugin):
    def __init__(self):
        self.sigma = 0.1
        self.epsilon = 0.25
        self._last_std = 0.0

    def configure(self, cfg: DictConfig) -> None:
        self.sigma = cfg.sigma
        self.epsilon = cfg.epsilon

    def execute(self, context: Context) -> Result:
        prior: np.ndarray = context.extra.get("prior", np.array([]))
        if len(prior) == 0:
            return Result(value=prior)

        noise = np.abs(np.random.normal(0, self.sigma, len(prior)))
        noise /= noise.sum() + 1e-8
        noisy = (1 - self.epsilon) * prior + self.epsilon * noise
        noisy /= noisy.sum() + 1e-8

        self._last_std = float(np.std(noise))
        return Result(value=noisy, meta={"noise": noise})

    def metrics(self) -> dict:
        return {
            "noise.type": "gaussian",
            "noise.sigma": self.sigma,
            "noise.epsilon": self.epsilon,
            "noise.std": self._last_std,
        }
