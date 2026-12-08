import chess
import torch
from car_v2.contracts import EvaluationContext,Position,SearchConfig
from car_v2.search import search
from car_v2.training import TrainingExample,supervised_loss
from experiments.ply_search import make_adapter,shared_digest
from experiments.t0 import CF_CONFIG

def test_native_ply_integration():
    torch.set_num_threads(1)
    base=make_adapter("Chessformer",42,CF_CONFIG)
    ply=make_adapter("PlyAttention",42,CF_CONFIG)
    assert shared_digest(base.model)==shared_digest(ply.model)
    positions=(Position(chess.STARTING_FEN,("e2e4",)),
               Position("4k3/8/8/8/8/8/p7/4K3 b - - 0 1"),
               Position("4k3/P7/8/8/8/8/8/4K3 w - - 0 1"))
    ctx=EvaluationContext()
    base.model.eval()
    ply.model.eval()
    batch,actions=ply.encode_batch(positions,ctx)
    with torch.no_grad():
        logits,v=ply.forward_batch(batch)
        _,w=base.forward_batch(base.encode_batch(positions,ctx)[0])
        torch.testing.assert_close(v,w,atol=1e-6,rtol=1e-5)
        detail=ply.forward_details(batch,return_attention=True)
        assert detail.attention_weights.shape[-1]==64
        for i,row in enumerate(actions):
            assert set(row)==set(positions[i].legal_actions())
            assert torch.isfinite(logits[i,:len(row)]).all()
            assert torch.isneginf(logits[i,len(row):]).all()
        # Compare selected rows against native absolute-board forward.
        full,_,_=ply.model(batch[0],batch[1],batch[2],
            boards=[p.board() for p in positions],return_4352_vocab=True)
        torch.testing.assert_close(logits,full.gather(1,batch[3]).masked_fill(batch[4],-torch.inf))
    ply.model.train()
    rows=tuple(TrainingExample(str(i),str(i),p,a[0],.2) for i,(p,a) in enumerate(zip(positions,actions)))
    policy,value,_,_=supervised_loss(ply,rows,ctx)
    (policy+value).backward()
    for m in (ply.model.token_projection,ply.model.policy_head.cross_attention.q_proj,ply.model.fc_value):
        assert m.weight.grad is not None and m.weight.grad.abs().sum()>0
    ply.model.eval()
    result=search(positions[0],ply,ctx,SearchConfig(4),(0,4))
    assert result.snapshots[-1].selected_action in actions[0]
