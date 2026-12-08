"""Adapter to the external, pinned Maia3/Chessformer source (not vendored).

Native model and native data helpers must come from the same source revision.
"""
from dataclasses import dataclass
import torch
from .contracts import EvaluationContext, Position
from .adapters import evaluate_row

SOURCE_REVISION = "ead9fd841dfb1e34dd7ed6fc66ac75aaf297b1bd"


@dataclass
class ChessformerAdapter:
    model: torch.nn.Module
    identity: str
    win_index: int
    loss_index: int
    device: str = "cpu"

    def __post_init__(self):
        if not self.identity or self.win_index not in range(3) or self.loss_index not in range(3) or self.win_index == self.loss_index:
            raise ValueError("Explicit value class semantics and identity required")
        if self.model.cfg.include_time_info:
            raise ValueError("Time-conditioned model unsupported by this study")
        from maia3.utils import get_all_possible_moves
        self._index = {a: i for i, a in enumerate(get_all_possible_moves())}
        if len(self._index) != 4352:
            raise ValueError("Unexpected native policy vocabulary")

    def encode(self, positions: tuple[Position, ...], context: EvaluationContext):
        from maia3.dataset import tokenize_board
        from maia3.utils import mirror_move
        if not positions:
            raise ValueError("Empty batch")
        rows, ids, actions = [], [], []
        history = int(self.model.cfg.history)
        if history < 1:
            raise ValueError("Invalid native history length")
        for position in positions:
            board = position.board()
            # Reconstruct chronological native token history, each frame encoded
            # by the native tokenizer, including its side-to-move convention.
            replay = board.root()
            frames = [tokenize_board(replay)]
            for move in board.move_stack:
                replay.push(move)
                frames.append(tokenize_board(replay))
            frames = frames[-history:]
            frames = [frames[0]] * (history-len(frames)) + frames
            rows.append(torch.cat(frames, dim=1))
            legal = tuple(sorted(m.uci() for m in board.legal_moves))
            if not legal:
                raise ValueError("Empty legal action set")
            actions.append(legal)
            ids.append([self._index[a if board.turn else mirror_move(a)] for a in legal])
        width = max(map(len, ids))
        index = torch.zeros(len(ids), width, dtype=torch.long, device=self.device)
        padding = torch.ones_like(index, dtype=torch.bool)
        for i, row in enumerate(ids):
            index[i,:len(row)] = torch.tensor(row, device=self.device)
            padding[i,:len(row)] = False
        return (torch.stack(rows).to(self.device),
                torch.full((len(rows),), context.self_elo, dtype=torch.float32, device=self.device),
                torch.full((len(rows),), context.opponent_elo, dtype=torch.float32, device=self.device),
                index, padding, tuple(actions))

    def encode_batch(self, positions, context):
        batch = self.encode(positions, context)
        return batch, batch[-1]

    def forward_batch(self, batch):
        tokens, own, opp, index, padding, actions = batch
        full_logits, wdl_logits, _ = self.model(tokens, own, opp)
        if full_logits.shape != (len(actions), 4352) or wdl_logits.shape != (len(actions), 3):
            raise ValueError("Unexpected native outputs")
        logits = full_logits.gather(1, index).masked_fill(padding, -torch.inf)
        wdl = wdl_logits.softmax(-1)
        value = (wdl[:, self.win_index] - wdl[:, self.loss_index]).unsqueeze(-1)
        return logits, value

    @torch.inference_mode()
    def evaluate(self, position, context):
        if self.model.training or position.terminal_value() is not None:
            raise ValueError("Inference requires eval mode and nonterminal position")
        if context.intervention_id != "none":
            raise ValueError("Interventions require explicit evaluator")
        batch = self.encode((position,), context)
        logits, value = self.forward_batch(batch)
        return evaluate_row(logits[0], value[0], batch[-1][0])

    def policy(self, position, context):
        return self.evaluate(position, context).policy

    def value(self, position, context):
        return self.evaluate(position, context).value
