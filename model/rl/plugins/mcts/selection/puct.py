"""
PUCT selection (Polynomial Upper Confidence Trees).
The formula used in AlphaZero:

  score = Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))

where:
  Q(s,a)  = mean value of child (value_sum / visit_count)
  P(s,a)  = prior probability from the network
  N(s)    = parent visit count
  N(s,a)  = child visit count
  c_puct  = exploration constant (hyperparameter)

The c_puct value controls the exploration/exploitation trade-off.
Higher c_puct = more exploration of high-prior, low-visit nodes.
"""
import math
from omegaconf import DictConfig
from model.base_state import Context, Result
from model.rl.plugins.mcts.selection.base import SelectionPlugin


class PUCTSelection(SelectionPlugin):
    def __init__(self):
        self.c_puct = 1.25
        self._last_scores = {}

    def configure(self, cfg: DictConfig) -> None:
        self.c_puct = cfg.c_puct

    def execute(self, context: Context) -> Result:
        """
        context.extra must contain:
          'parent_visits': int
          'children': list of dicts with keys:
                      'action', 'visit_count', 'value_sum', 'prior_prob'
        Returns the action string of the selected child.
        """
        parent_visits = context.extra.get("parent_visits", 1)
        children = context.extra.get("children", [])

        best_score = -float("inf")
        best_action = None
        self._last_scores = {}

        for child in children:
            n = child["visit_count"]
            q = child["value_sum"] / n if n > 0 else 0.0

            q = -q if n > 0 else 0.0
            u = self.c_puct * child["prior_prob"] * math.sqrt(parent_visits) / (1 + n)
            score = q + u
            self._last_scores[child["action"]] = score
            if score > best_score:
                best_score = score
                best_action = child["action"]

        return Result(value=best_action, meta={"best_score": best_score})

    def metrics(self) -> dict:
        scores = list(self._last_scores.values())
        return {
            "selection.formula": "puct",
            "selection.c_puct": self.c_puct,
            "selection.score_range": max(scores) - min(scores) if scores else 0.0,
        }
