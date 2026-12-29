import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    # TODO: normalize over the last dim, then affine-transform with gamma and beta
    mean = x.sum(dim=-1, keepdim=True) / x.shape[-1]
    var = torch.sum((x - mean) ** 2, dim=-1, keepdim=True) / x.shape[-1]

    norm = (x - mean) / torch.sqrt(var + eps)

    return gamma * norm + beta