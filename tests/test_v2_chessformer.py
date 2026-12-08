"""Integration test against the actual pinned external source, not a mock."""
from collections import deque
from types import SimpleNamespace
import chess
import torch

from maia3.models import MAIA3Model
from maia3.dataset import tokenize_board, get_historical_tokens, get_legal_moves_mask
from maia3.utils import get_all_possible_moves
from car_v2.chessformer_adapter import ChessformerAdapter
from car_v2.contracts import EvaluationContext, Position, SearchConfig
from car_v2.search import search
from car_v2.training import TrainingExample, TrainingConfig, Trainer

torch.set_num_threads(1)


def make_adapter():
    cfg = SimpleNamespace(history=8, use_padding=True, include_time_info=False,
        dim_emb=8, dim_vit=16, head_hid_dim=16, num_blocks=1, num_heads=2,
        mlp_ratio=2., dropout=0., use_gab=True, use_relative_bias=False,
        use_absolute_pe=False, use_rms_norm=True, omit_qkv_biases=True,
        activation="gelu", gab_gen_size=4, gab_per_square_dim=0,
        gab_intermediate_dim=8)
    # Fresh training uses explicit win/draw/loss indices 0/1/2, not
    # an assertion about the label convention of old upstream weights.
    return ChessformerAdapter(MAIA3Model(cfg), "fresh-native-fixture", 0, 2)


def test_native_history_policy_and_value():
    adapter = make_adapter()
    adapter.model.eval()
    positions = (
        Position(chess.STARTING_FEN, ("e2e4","e7e5","g1f3")),
        Position("4k3/8/8/8/8/8/p7/4K3 b - - 0 1"),
        Position("4k3/P7/8/8/8/8/8/4K3 w - - 0 1"),
    )
    lookup = {a:i for i,a in enumerate(get_all_possible_moves())}
    ctx = EvaluationContext()
    batch, actions = adapter.encode_batch(positions,ctx)
    tokens, own, opp, ids, padding, _ = batch
    for i,p in enumerate(positions):
        b = chess.Board(p.initial_fen)
        hist = deque([tokenize_board(b)],maxlen=8)
        for u in p.moves:
            b.push_uci(u)
            hist.append(tokenize_board(b))
        expected = get_historical_tokens(hist,adapter.model.cfg,0.,0.,0.,0.)[:,:96]
        torch.testing.assert_close(tokens[i],expected,atol=0,rtol=0)
        mask = get_legal_moves_mask(b,lookup)
        assert set(ids[i,~padding[i]].tolist()) == set(mask.nonzero().flatten().tolist())
    with torch.no_grad():
        logits, value = adapter.forward_batch(batch)
        full, wdl, _ = adapter.model(tokens,own,opp)
        torch.testing.assert_close(logits,full.gather(1,ids).masked_fill(padding,-torch.inf))
        probs = wdl.softmax(-1)
        torch.testing.assert_close(value[:,0],probs[:,0]-probs[:,2])
    result = search(positions[0],adapter,ctx,SearchConfig(2))
    assert result.snapshots[-1].selected_action in actions[0]


def test_native_joint_training():
    adapter = make_adapter()
    p = Position(chess.STARTING_FEN)
    examples = (TrainingExample("1","g",p,"e2e4",.5),
                TrainingExample("2","g",p.play("e2e4"),"e7e5",-.5))
    trainer = Trainer(adapter,examples,TrainingConfig(steps=2,batch_size=2),
                      EvaluationContext(),"synthetic-chessformer")
    trainer.train_until(2)
    for param in (adapter.model.fc_value.weight, adapter.model.proj_sq_from.weight,
                  adapter.model.token_projection.weight):
        assert param.grad is not None and param.grad.abs().sum() > 0
