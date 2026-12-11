import json
import chess
import pytest
from experiments.data_pipeline import select, position_key
from car_v2.contracts import Position


def test_selection_reconstructs_and_excludes(tmp_path):
    games = [
        {"game-id":"a","moves-uci":"e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7"},
        {"game-id":"b","moves-uci":"d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3 e8g8"},
    ]
    path = tmp_path / "raw.jsonl"
    path.write_text("\n".join(json.dumps(g) for g in games))
    groups = {"train":{0},"val":{1},"test":set()}
    val = select(path,groups,"val",2,42)
    train = select(path,groups,"train",2,42,{r["position_key"] for r in val})
    assert train == select(path,groups,"train",2,42,{r["position_key"] for r in val})
    assert {r["game_id"] for r in train} == {"a"}
    assert {r["game_id"] for r in val} == {"b"}
    for row in train+val:
        b = Position(row["initial_fen"],tuple(row["moves"])).board()
        assert b.fen(en_passant="fen") == row["fen"]
        assert row["human_action"] in {m.uci() for m in b.legal_moves}
        assert position_key(b) == row["position_key"]
    with pytest.raises(ValueError,match="Insufficient"):
        select(path,groups,"train",100,42)
