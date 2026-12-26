# Cell 1
import torch

def cross_entropy(logits, targets):
    # TODO: numerically stable mean cross-entropy
    logits = logits - logits.max(dim=-1, keepdim=True).values
    
    log_total = torch.log(torch.exp(logits).sum(dim=-1, keepdim=True))
    
    log_probs = logits - log_total
    rows = torch.arange(logits.shape[0])
    return -log_probs[rows, targets].mean()