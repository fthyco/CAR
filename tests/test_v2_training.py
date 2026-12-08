import chess
import pytest
import torch
from car_v2.adapters import CARAdapter
from car_v2.contracts import Position, EvaluationContext
from car_v2.controlled_models import make_controlled_model
from car_v2.encoding import CARCodec
from car_v2.training import TrainingExample, TrainingConfig, Trainer, EpochSampler

torch.set_num_threads(1)


def fixtures():
    p = Position(chess.STARTING_FEN)
    q = p.play("e2e4")
    r = q.play("e7e5")
    return tuple(TrainingExample(str(i), "fixture-game", pos, move, v)
                 for i, (pos, move, v) in enumerate(((p, "e2e4", .2), (q, "e7e5", -.2), (r, "g1f3", .1))))


def make_trainer(kind="CAR", seed=42):
    torch.manual_seed(7)
    model = make_controlled_model(kind, d_model=16,
        board_encoder={"num_layers":1,"num_filters":16},
        move_encoder={"embedding_dim":16,"structural_dim":4,"tactical_dim":4,
                      "positional_dim":4,"semantic_dim":4,"mixer_hidden_dim":16,"mixer_layers":1},
        cross_attention={"num_layers":1,"num_heads":2,"dropout":.1},
        ffn={"expansion_ratio":2,"dropout":.1},
        self_attention={"enabled":True,"num_layers":1,"num_heads":2,"dropout":.1})
    return Trainer(CARAdapter(model, kind, CARCodec(None)), fixtures(),
                   TrainingConfig(steps=4,batch_size=2,seed=seed),
                   EvaluationContext(), "synthetic-fixture")


def test_sampler_epoch_and_random_access():
    s = EpochSampler(5, 3, 42)
    a = s.batch(0) + s.batch(1)
    assert sorted(a[:5]) == list(range(5))
    assert s.batch(4) == EpochSampler(5,3,42).batch(4)


def test_exact_resume(tmp_path):
    full = make_trainer()
    all_rows = []
    full.train_until(4, all_rows.append)
    partial = make_trainer()
    rows = []
    partial.train_until(2, rows.append)
    path = tmp_path / "checkpoint.pt"
    partial.save(path)
    resumed = make_trainer()
    resumed.restore(path)
    resumed.train_until(4, rows.append)
    assert rows == all_rows
    for a,b in zip(full.adapter.model.state_dict().values(),resumed.adapter.model.state_dict().values()):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    with pytest.raises(ValueError, match="identity"):
        make_trainer(seed=123).restore(path)


@pytest.mark.parametrize("kind", ["CAR", "CAR-Global", "CAR-StateValue", "CAR-Global-StateValue", "SquarePair"])
def test_paired_training(kind):
    t = make_trainer(kind)
    rows = []
    t.train_until(2, rows.append)
    assert [r["sample_ids"] for r in rows] == [[str(i) for i in EpochSampler(3,2,42).batch(s)] for s in range(2)]
    assert t.step == 2
    assert all(r["grad_norm"] > 0 for r in rows)
