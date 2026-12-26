# Cell 1
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        # TODO: store d_head, create q/k/v/out projections (all bias=False)
        print(d_model, num_heads)
        assert d_model%num_heads == 0
        self.num_heads = num_heads
        self.d_model = d_model//num_heads
        self.q_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.k_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.v_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.o_proj = torch.nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None):
        # x: (B, T, d_model); mask: (T, T) of 0 and -inf, or None
        # TODO: project, reshape into heads, scaled dot-product, mask, softmax, combine, reshape back, out_proj
        B,T,_ = x.shape
        Q = self.q_proj(x)
        Q = Q.view(B,T,self.num_heads,self.d_model)
        Q = Q.transpose(1,2)
        
        K = self.q_proj(x)
        K = K.view(B,T,self.num_heads,self.d_model)
        K = K.transpose(1,2)
        
        V = self.q_proj(x)
        V = V.view(B,T,self.num_heads,self.d_model)
        V = V.transpose(1,2)
        
        scores = Q @ K.transpose(-2,-1)
        scores = scores / self.d_model**2
        if mask is not None:
            scores = scores + mask
        
        weights = F.softmax(scores, dim=-1)
        out = weights @ V
        out = out.transpose(1,2)
        out = out.contiguous().view(B,T,-1)
        
        return self.o_proj(out)