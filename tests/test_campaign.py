"""Exercise the actual analysis, intervention, training and aggregation paths."""
import chess
import chess.engine
import json
import shutil
import torch
import pytest
from car_v2.contracts import Position,SearchConfig
from car_v2.adapters import CARAdapter
from car_v2.training import TrainingExample,supervised_loss
from experiments.representation_pilot import make,CTX,tensor_digest
from experiments.campaign_analysis import analyze,cka,geometry
from experiments.campaign_learning import stop_attention_gradient,run_learning
from experiments.campaign_search import score_position,run_search,Intervention
from experiments.confirmation_data import new_groups,load_confirmation
from experiments.campaign_report import paired_stats
from experiments.data_pipeline import digest

torch.set_num_threads(1)

def rows():
    moves=("e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1")
    return tuple(TrainingExample(str(i),str(i),Position(chess.STARTING_FEN,moves[:i]),moves[i],.2)
                 for i in range(2,len(moves)))

def test_geometry_and_probes():
    m={k:make(k,42) for k in ("Local","Global","CAR")}
    r=rows()
    a=analyze(m,r[:4],r[4:])
    assert len(a["models"]["CAR"]["layers"])==5
    assert all(abs(x-1)<1e-6 for x in a["cka"]["Local/Global"])
    x=torch.randn(4,64,32)
    assert abs(cka(x,x)-1)<1e-6 and geometry(x)["effective_rank"]>1

def test_gradient_intervention():
    a=CARAdapter(make("CAR",42),"normal")
    b=CARAdapter(stop_attention_gradient(make("CAR",42)),"stop")
    batch,_=a.encode_batch(tuple(e.position for e in rows()),CTX)
    z,v=a.forward_batch(batch);q,w=b.forward_batch(batch)
    torch.testing.assert_close(z,q);torch.testing.assert_close(v,w)
    for adapter in (a,b):
        p,_,_,_=supervised_loss(adapter,rows(),CTX);p.backward()
        assert adapter.model.policy.attn.in_proj_weight.grad.abs().sum()>0
    assert not torch.equal(a.model.backbone.stem[0].weight.grad,b.model.backbone.stem[0].weight.grad)

def test_search_and_learning(tmp_path):
    r=rows()
    models={k:make(k,42) for k in ("Local","Global","CAR")}
    report=run_learning(models,r[:4],r[4:],42,tmp_path,rounds=1,n=2,budget=2,steps=2,probe_steps=2)
    assert len(report["models"])==9
    a=CARAdapter(models["CAR"].eval(),"CAR/native")
    for scope in ("root","internal","all"):
        for mode in ("global","noise"):
            s=run_search(r[0].position,Intervention(a,r[0].position,scope,mode),(0,2))
            assert s["snapshots"][-1]["actual_network_requests"]==3
    engine=shutil.which("stockfish") or "/usr/games/stockfish"
    with chess.engine.SimpleEngine.popen_uci(engine) as e:
        e.configure({"Threads":1,"Hash":32})
        result=score_position(r[0],{"CAR/native":a},e,(0,2),nodes=100)
    assert result["models"]["CAR/native"]["snapshots"][-1]["q_mae"] is not None

def test_confirmation_and_stats(tmp_path):
    raw=tmp_path/"raw.jsonl"
    raw.write_text("\n".join(json.dumps({"game-id":g}) for g in ("old","new","old","other")))
    assert new_groups(raw,{0},{"old"})=={1,3}
    r=rows()[0]
    row={"sample_id":r.sample_id,"game_id":r.game_id,"initial_fen":r.position.initial_fen,
         "moves":list(r.position.moves),"target_action":r.target_action,"target_value":r.target_value}
    f=tmp_path/"test.jsonl";f.write_text(json.dumps(row)+"\n")
    (tmp_path/"manifest.json").write_text(json.dumps({"purpose":"independent-game-groups","sha256":digest(f),"rows":1}))
    assert load_confirmation(tmp_path)==(r,)
    s=paired_stats({42:{"a":("g",1.)},123:{"a":("g",2.)},456:{"a":("g",3.)}})
    assert s["mean"]==2 and s["game_cluster_ci95"]==[2.,2.]
