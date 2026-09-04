"""
No noise strategy. Baseline for ablation.
Use this to measure: what is the pure effect of Dirichlet noise?
"""
from omegaconf import DictConfig
from model.base_state import Context, Result
from model.rl.plugins.mcts.noise.base import NoisePlugin


class NoNoise(NoisePlugin):
    def configure(self, cfg: DictConfig) -> None:
        pass

    def execute(self, context: Context) -> Result:
        prior = context.extra.get("prior", [])
        return Result(value=prior)

    def metrics(self) -> dict:
        return {"noise.type": "none", "noise.applied": 0}
