"""T0: paired real-data training sanity, not a performance comparison."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time
from types import SimpleNamespace

import torch

from car_v2.adapters import CARAdapter
from car_v2.chessformer_adapter import ChessformerAdapter, SOURCE_REVISION
from car_v2.contracts import EvaluationContext, SearchConfig
from car_v2.controlled_models import make_controlled_model
from car_v2.encoding import CARCodec
from car_v2.search import search
from car_v2.training import TrainingConfig, Trainer, supervised_loss
from .data_loader import load_split
from .data_pipeline import digest

KINDS = ("CAR", "CAR-Global", "CAR-StateValue", "CAR-Global-StateValue", "SquarePair", "Chessformer")
DATA_HASHES = {"train": "d9adc29b55ed2075ab04797a9a271736bf86ac5b5f05ee791057c74f1ab338c4",
               "val": "fc71d576530bdea8bbcaad5ef2c9cd7b323a030a6829f6b8ffde1b03b0c78aab"}
CAR_CONFIG = dict(d_model=32, board_encoder={"num_layers":2,"num_filters":32},
    move_encoder={"embedding_dim":32,"structural_dim":6,"tactical_dim":12,
                  "positional_dim":8,"semantic_dim":6,"mixer_hidden_dim":64,"mixer_layers":2},
    cross_attention={"num_layers":2,"num_heads":4,"dropout":0.},
    ffn={"expansion_ratio":2,"dropout":0.},
    score_head={"hidden_dim":32,"num_layers":2}, value_head={"hidden_dim":32,"num_layers":2},
    self_attention={"enabled":True,"num_layers":1,"num_heads":4,"dropout":0.})
CF_CONFIG = dict(history=8,use_padding=True,include_time_info=False,
    dim_emb=16,dim_vit=32,head_hid_dim=32,num_blocks=2,num_heads=4,
    mlp_ratio=2.,dropout=0.,use_gab=True,use_relative_bias=False,
    use_absolute_pe=False,use_rms_norm=True,omit_qkv_biases=True,
    activation="gelu",gab_gen_size=8,gab_per_square_dim=0,gab_intermediate_dim=16)


def make_adapter(kind, seed):
    torch.manual_seed(seed)
    if kind == "Chessformer":
        from maia3.models import MAIA3Model
        return ChessformerAdapter(MAIA3Model(SimpleNamespace(**CF_CONFIG)),kind,0,2)
    return CARAdapter(make_controlled_model(kind,**CAR_CONFIG),kind,CARCodec(None))


def grad_groups(adapter):
    model = adapter.model
    if adapter.identity == "Chessformer":
        groups = {"backbone":model.token_projection,"policy":model.proj_sq_from,"value":model.fc_value}
    elif adapter.identity == "SquarePair":
        groups = {"backbone":model.board_encoder,"policy":model.source,"value":model.value_head}
    else:
        m = getattr(model,"native",model)
        groups = {"backbone":m.board_encoder,"policy":m.policy_head,"value":m.value_head}
    return {name:float(sum(p.grad.detach().square().sum().item() for p in module.parameters()
                           if p.grad is not None)**.5) for name,module in groups.items()}


@torch.no_grad()
def metrics(adapter, examples, context):
    model = adapter.model
    mode = model.training
    model.eval()
    try:
        nll,mse,logits,labels = supervised_loss(adapter,examples,context)
        return {"policy_nll":float(nll),"value_mse":float(mse),
                "accuracy":float((logits.argmax(1)==labels).float().mean())}
    finally:
        model.train(mode)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=KINDS,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for split, expected in DATA_HASHES.items():
        if digest(a.data/f"{split}.jsonl") != expected:
            raise ValueError("Unexpected pilot data hash")
    train,val = load_split(a.data,"train"),load_split(a.data,"val")
    if len(train)!=32 or len(val)!=8 or {e.game_id for e in train}&{e.game_id for e in val}:
        raise ValueError("Invalid T0 data")
    cfg = TrainingConfig(steps=128,seed=42,batch_size=32)
    ctx = EvaluationContext()
    adapter = make_adapter(a.kind,cfg.seed)
    trainer = Trainer(adapter,train,cfg,ctx,"T0-real-data-v1")
    order = sha256()
    records, checkpoints, gradients = [],[],[]
    start = time.perf_counter()

    def snapshot(step):
        entry = {"step":step,"train":metrics(adapter,train,ctx),"val":metrics(adapter,val,ctx)}
        path = a.out/f"step-{step:04d}.pt"
        trainer.save(path)
        checkpoints.append({"step":step,"file":path.name,"sha256":digest(path)})
        records.append(entry)
        print(a.kind,json.dumps(entry),flush=True)

    def on_step(row):
        order.update(json.dumps(row["sample_ids"],separators=(",",":")).encode()+b"\n")
        if row["step"]==1:
            gradients.append(grad_groups(adapter))
        with (a.out/"steps.jsonl").open("a") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        if row["step"] in (100,128):
            snapshot(row["step"])

    snapshot(0)
    trainer.train_until(128,on_step)
    restored = make_adapter(a.kind,cfg.seed)
    reload = Trainer(restored,train,cfg,ctx,"T0-real-data-v1")
    reload.restore(a.out/"step-0128.pt")
    for name,tensor in adapter.model.state_dict().items():
        torch.testing.assert_close(tensor,restored.model.state_dict()[name],rtol=0,atol=0)
    if reload.step !=128 or not torch.equal(reload.rng_state,trainer.rng_state):
        raise RuntimeError("Checkpoint roundtrip failed")
    restored.model.eval()
    smoke = []
    for e in val[:2]:
        result = search(e.position,restored,ctx,SearchConfig(25),(0,8,25))
        for s in result.snapshots:
            if s.selected_action not in e.position.legal_actions() or sum(edge.visits for edge in s.edges)!=s.simulations:
                raise RuntimeError("Search invariant failed")
        smoke.append({"sample_id":e.sample_id,"snapshots":[asdict(s) for s in result.snapshots]})
    gates = {"gradient_flow":all(x>0 for x in gradients[0].values()),
             "train_policy_improvement":records[-1]["train"]["policy_nll"]<records[0]["train"]["policy_nll"],
             "train_value_improvement":records[-1]["train"]["value_mse"]<records[0]["train"]["value_mse"],
             "checkpoint_roundtrip":True,"search_smoke":True}
    report = {"protocol":"T0-real-data-v1","kind":a.kind,"code_commit":os.environ.get("GITHUB_SHA"),
              "data_run":48034625300,"data_hashes":DATA_HASHES,"source_revision":SOURCE_REVISION if a.kind=="Chessformer" else None,
              "model_config":CF_CONFIG if a.kind=="Chessformer" else CAR_CONFIG,
              "training":asdict(cfg),"context":asdict(ctx),"sample_order_sha256":order.hexdigest(),
              "parameters":sum(p.numel() for p in adapter.model.parameters() if p.requires_grad),
              "torch":str(torch.__version__),"platform":platform.platform(),"cpu_threads":torch.get_num_threads(),
              "wall_seconds":time.perf_counter()-start,"first_step_gradients":gradients[0],
              "records":records,"checkpoints":checkpoints,"search_smoke":smoke,"gates":gates}
    (a.out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(a.kind,"gates",gates,flush=True)
    if not all(gates.values()):
        raise SystemExit("T0 gate failed; inspect report")


if __name__ == "__main__":
    main()
