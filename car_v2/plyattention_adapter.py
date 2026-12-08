"""Native PlyAttention policy with the unchanged Chessformer state-value path.

Reuse the verified history/vocabulary codec. Orient source/destination and
promotion from the native vocabulary, preserving the sorted absolute UCI order
required by the search contract. No upstream architecture code is copied.
"""
import chess
import torch
from .chessformer_adapter import ChessformerAdapter


class PlyAttentionAdapter(ChessformerAdapter):
    def __post_init__(self):
        super().__post_init__()
        moves=tuple(self._index)
        self._src=torch.tensor([chess.parse_square(a[:2]) for a in moves],dtype=torch.long)
        self._dst=torch.tensor([chess.parse_square(a[2:4]) for a in moves],dtype=torch.long)
        self._promo=torch.tensor([" qrbn".index(a[4]) if len(a)==5 else 0 for a in moves],dtype=torch.long)

    def forward_details(self,batch,return_attention=False):
        tokens,own,opp,index,padding,actions=batch
        return self.model.forward_with_details(tokens,own,opp,
            self._src.to(index.device)[index],
            self._dst.to(index.device)[index],
            self._promo.to(index.device)[index],~padding,
            return_attention=return_attention)

    def forward_batch(self,batch):
        details=self.forward_details(batch)
        logits=details.logits_legal
        wdl=details.logits_value.softmax(-1)
        value=(wdl[:,self.win_index]-wdl[:,self.loss_index]).unsqueeze(-1)
        if logits.shape!=batch[3].shape or value.shape!=(len(batch[-1]),1):
            raise ValueError("Unexpected native PlyAttention outputs")
        return logits,value
