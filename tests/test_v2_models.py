import chess
import pytest
import torch
from car_v2.adapters import CARAdapter
from car_v2.contracts import EvaluationContext, Position
from car_v2.encoding import CARCodec, action_vocabulary, encode_board
from car_v2.controlled_models import make_controlled_model

torch.set_num_threads(1)
KWARGS = dict(d_model=16, board_encoder={"num_layers":1,"num_filters":16},
    move_encoder={"embedding_dim":16,"structural_dim":4,"tactical_dim":4,
                  "positional_dim":4,"semantic_dim":4,"mixer_hidden_dim":16,"mixer_layers":1},
    cross_attention={"num_layers":1,"num_heads":2,"dropout":0.},
    ffn={"expansion_ratio":2,"dropout":0.},
    self_attention={"enabled":True,"num_layers":1,"num_heads":2,"dropout":0.})
POSITIONS = (Position(chess.STARTING_FEN), Position(chess.STARTING_FEN, ("e2e4",)))
CONTEXT = EvaluationContext()


@pytest.mark.parametrize("kind", ["CAR","CAR-Global","CAR-StateValue","CAR-Global-StateValue","SquarePair"])
def test_training_and_inference(kind):
    torch.manual_seed(42)
    model = make_controlled_model(kind, **KWARGS)
    adapter = CARAdapter(model, kind, CARCodec(None))
    batch = adapter.codec.encode(POSITIONS, CONTEXT)
    logits, values = adapter.forward_batch(batch)
    loss = torch.nn.functional.cross_entropy(logits, torch.zeros(2,dtype=torch.long)) + values.square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    result = adapter.evaluate(POSITIONS[0], CONTEXT)
    assert result.policy.actions == POSITIONS[0].legal_actions()


def test_original_forward_and_padding_parity():
    model = make_controlled_model("CAR", **KWARGS).eval()
    a = CARAdapter(model, "fixture", CARCodec())
    batch = a.codec.encode(POSITIONS, CONTEXT)
    with torch.no_grad():
        p, v = a.forward_batch(batch)
        q, w, _ = model(batch.board, batch.move_ids, batch.padding, elo=batch.elo,search_budget=batch.budget)
        torch.testing.assert_close(p,q)
        torch.testing.assert_close(v,w)
        short = CARAdapter(model,"fixture",CARCodec(None))
        r = short.codec.encode(POSITIONS,CONTEXT)
        x,y = short.forward_batch(r)
        torch.testing.assert_close(p[:,:x.shape[1]],x,atol=1e-5,rtol=1e-4)
        torch.testing.assert_close(v,y,atol=1e-5,rtol=1e-4)


def test_native_codec_parity():
    fast_core = pytest.importorskip("fast_core")
    env = fast_core.ChessEnv()
    assert tuple(env.idx_to_move[i] for i in range(env.action_size)) == action_vocabulary()
    for p in (*POSITIONS,Position("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),
              Position("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")):
        board = p.board()
        state = env.get_state_from_fen(board.fen(en_passant="fen"))
        expected = torch.tensor(env.get_encoded_state(state)).reshape(18,8,8)
        torch.testing.assert_close(encode_board(board),expected,rtol=0,atol=0)
