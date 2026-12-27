import torch

def cross_entropy(logits, targets):
    # TODO: numerically stable mean cross-entropy
    max_logit = torch.max(logits, dim=-1, keepdim=True).values
    logsumexp = max_logit.squeeze(-1) + torch.log(torch.sum(torch.exp(logits - max_logit), dim=-1))

    indices = torch.arange(len(targets))
    target_logits = logits[indices, targets]

    return (logsumexp - target_logits).mean()