"""Controlled CNN representation learning via action-conditioned readouts."""
from dataclasses import dataclass
import torch
from torch import nn

KINDS=("Local","Global","CAR")

@dataclass(frozen=True)
class ModelConfig:
    width:int=32
    blocks:int=4
    heads:int=4
    def __post_init__(self):
        if self.width<8 or self.width%8 or self.blocks<1 or self.heads<1 or self.width%self.heads:
            raise ValueError("Invalid model config")

class ResidualBlock(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(d,d,3,padding=1,bias=False),nn.GroupNorm(8,d),nn.GELU(),
            nn.Conv2d(d,d,3,padding=1,bias=False),nn.GroupNorm(8,d))
        self.act=nn.GELU()
    def forward(self,x):
        return self.act(x+self.conv(x))

class BoardEncoder(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        d=cfg.width
        self.stem=nn.Sequential(nn.Conv2d(18,d,3,padding=1,bias=False),nn.GroupNorm(8,d),nn.GELU())
        self.blocks=nn.ModuleList(ResidualBlock(d) for _ in range(cfg.blocks))
    def layers(self,board):
        x=self.stem(board)
        yield x
        for block in self.blocks:
            x=block(x)
            yield x
    def forward(self,board,depth=None):
        if depth is None:depth=len(self.blocks)
        if not 0<=depth<=len(self.blocks):raise ValueError("Invalid layer")
        for i,x in enumerate(self.layers(board)):
            if i==depth:return x.flatten(2).transpose(1,2)
        raise RuntimeError("Missing layer")

class ActionReadout(nn.Module):
    """Same local constructor/scorer; Global and CAR have identical parameterization."""
    def __init__(self,cfg,kind):
        super().__init__()
        if kind not in KINDS:raise ValueError(kind)
        self.kind=kind
        d=cfg.width
        self.src=nn.Linear(d,d,bias=False)
        self.dst=nn.Linear(d,d,bias=False)
        self.promo=nn.Embedding(5,d)
        self.bias=nn.Parameter(torch.zeros(d))
        self.position=nn.Parameter(torch.zeros(1,64,d))
        self.ffn=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
        self.scorer=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Linear(d,1))
        if kind!="Local":
            self.query_norm=nn.LayerNorm(d)
            self.attn=nn.MultiheadAttention(d,cfg.heads,batch_first=True,bias=False,dropout=0.)
    def forward(self,board,src,dst,promo,padding,return_attention=False):
        b=board+self.position
        def gather(i):
            return b.gather(1,i.unsqueeze(-1).expand(-1,-1,b.shape[-1]))
        m=self.src(gather(src))+self.dst(gather(dst))+self.promo(promo)+self.bias
        weights=None
        if self.kind!="Local":
            query=m if self.kind=="CAR" else b.mean(1,keepdim=True).expand_as(m)
            c,weights=self.attn(self.query_norm(query),b,b,need_weights=return_attention,
                               average_attn_weights=False)
            m=m+c
        m=m+self.ffn(m)
        scores=self.scorer(m).squeeze(-1).masked_fill(padding,-torch.inf)
        return scores,m.masked_fill(padding.unsqueeze(-1),0.),weights

class RepresentationModel(nn.Module):
    def __init__(self,cfg=ModelConfig(),kind="CAR",depth=None):
        super().__init__()
        self.cfg,self.kind,self.depth=cfg,kind,depth
        # The backbone and value are initialized before the differing readout.
        self.backbone=BoardEncoder(cfg)
        d=cfg.width
        self.value=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Linear(d,1),nn.Tanh())
        self.policy=ActionReadout(cfg,kind)
    def forward(self,batch):
        board=self.backbone(batch.board,self.depth)
        logits,_,_=self.policy(board,batch.source,batch.destination,batch.promotion,batch.padding)
        value=self.value(board.mean(1))
        return logits,value
