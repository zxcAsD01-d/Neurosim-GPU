"""Differentiable PyTorch reference for small CPU checks."""
import torch
from torch.nn import functional as F

def ref_nmda_dendritic_scan(ug, ud, us, lam_d, lam_s, lam_a, w_gd, w_ds, coup, beta):
    B, T, N = ug.shape
    s = torch.zeros((B, N), device=ug.device, dtype=torch.float32)
    d = torch.zeros((B, N), device=ug.device, dtype=torch.float32)
    a = torch.zeros((B, N), device=ug.device, dtype=torch.float32)
    ss, ds = [], []
    for t in range(T):
        g = torch.sigmoid(ug[:, t].float() + w_gd * d)
        zd = torch.tanh(ud[:, t].float() + w_ds * s)
        d = lam_d * d + (1.0 - lam_d) * (g * zd)
        xs = us[:, t].float() + coup * d - beta * a
        s = lam_s * s + (1.0 - lam_s) * F.silu(xs)
        a = lam_a * a + (1.0 - lam_a) * torch.sigmoid(s)
        ss.append(s); ds.append(d)
    return torch.stack(ss, dim=1), torch.stack(ds, dim=1)
