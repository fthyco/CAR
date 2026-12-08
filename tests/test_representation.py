import chess
import torch
import pytest
from car_v2.model import ModelConfig,RepresentationModel,KINDS
from car_v2.adapters import CARAdapter
from car_v2.contracts import Position,EvaluationContext,SearchConfig
from car_v2.training import Trainer,TrainingConfig,TrainingExample,supervised_loss
from car_v2.search import search

torch.set_num_threads(1)
CTX=EvaluationContext()
CFG=ModelConfig(width=16,blocks=2,heads=2)

def model(kind):
    torch.manual_seed(42)
    return RepresentationModel(CFG,kind)

def examples():
    p=Position(chess.STARTING_FEN)
    q=p.play("e2e4")
    r=Position("4k3/8/8/8/8/8/p7/4K3 b - - 0 1")
    return tuple(TrainingExample(str(i),str(i),x,a,.2) for i,(x,a) in enumerate(
        [(p,"e2e4"),(q,"e7e5"),(r,"a2a1q")]))

def test_initialization_and_capacity():
    local,glob,car=[model(k) for k in KINDS]
    for m in (glob,car):
        for n,v in local.state_dict().items():
            torch.testing.assert_close(v,m.state_dict()[n],rtol=0,atol=0)
    assert sum(p.numel() for p in glob.parameters())==sum(p.numel() for p in car.parameters())
    batch,_=CARAdapter(car,"CAR").encode_batch(tuple(e.position for e in examples()),CTX)
    assert batch.source[2,batch.actions[2].index("a2a1q")]==chess.A2
    assert batch.promotion[2,batch.actions[2].index("a2a1q")]==1
    for m in (local,glob,car):
        m.eval()
        with torch.no_grad():
            l,v=m(batch)
            assert torch.isfinite(l[~batch.padding]).all()
            assert torch.isneginf(l[batch.padding]).all()
            torch.testing.assert_close(v,local(batch)[1])

@pytest.mark.parametrize("kind",KINDS)
def test_training_search_and_frozen_probe(kind,tmp_path):
    m=model(kind)
    a=CARAdapter(m,kind)
    rows=examples()
    p,v,_,_=supervised_loss(a,rows,CTX)
    (p+v).backward()
    assert m.backbone.stem[0].weight.grad.abs().sum()>0
    t=Trainer(a,rows,TrainingConfig(steps=4,batch_size=2),CTX,"test")
    t.train_until(2)
    t.save(tmp_path/"model.pt")
    t2=Trainer(CARAdapter(model(kind),kind),rows,TrainingConfig(steps=4,batch_size=2),CTX,"test")
    t2.restore(tmp_path/"model.pt")
    t.train_until(4)
    t2.train_until(4)
    for x,y in zip(m.state_dict().values(),t2.adapter.model.state_dict().values()):
        torch.testing.assert_close(x,y,rtol=0,atol=0)
    m.eval()
    s=search(rows[0].position,a,CTX,SearchConfig(4),(0,4))
    assert s.snapshots[-1].selected_action in rows[0].position.legal_actions()
    probe=model("Local")
    probe.backbone.load_state_dict(m.backbone.state_dict())
    probe.backbone.requires_grad_(False)
    before={k:v.clone() for k,v in probe.backbone.state_dict().items()}
    t=Trainer(CARAdapter(probe,"probe"),rows,TrainingConfig(steps=2,batch_size=2),CTX,"probe")
    t.train_until(2)
    for k,v in probe.backbone.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
