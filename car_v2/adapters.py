"""Single neural adapter for all controlled CNN readouts."""
from dataclasses import dataclass,field
import torch
from .contracts import Evaluation,Policy
from .encoding import BoardCodec

@dataclass
class CARAdapter:
    model:torch.nn.Module
    identity:str
    codec:BoardCodec=field(default_factory=BoardCodec)
    device:str="cpu"

    def encode_batch(self,positions,context):
        batch=self.codec.encode(positions,context,self.device)
        return batch,batch.actions

    def forward_batch(self,batch):
        logits,value=self.model(batch)
        if logits.shape!=batch.padding.shape or value.shape!=(len(batch.actions),1):
            raise ValueError("Invalid model output")
        return logits,value

    @torch.inference_mode()
    def evaluate(self,position,context):
        if self.model.training or position.terminal_value() is not None or context.intervention_id!="none":
            raise ValueError("Invalid inference request")
        batch,_=self.encode_batch((position,),context)
        logits,value=self.forward_batch(batch)
        actions=batch.actions[0]
        legal=logits[0,:len(actions)]
        if not torch.isfinite(legal).all():raise ValueError("Invalid legal logits")
        return Evaluation(Policy(actions,tuple(legal.softmax(0).cpu().tolist())),float(value.item()))

    def policy(self,position,context):
        return self.evaluate(position,context).policy

    def value(self,position,context):
        return self.evaluate(position,context).value
