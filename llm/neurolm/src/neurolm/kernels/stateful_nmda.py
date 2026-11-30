"""CUDA scan with differentiable initial and terminal cortical states."""
import torch
import triton

from .triton_nmda import _nmda_dendritic_fwd_kernel, _nmda_dendritic_bwd_kernel


class StatefulNMDAScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ug, ud, us, ld, ls, la, wgd, wds, coupling, beta, s0, d0, a0):
        inputs = tuple(t.contiguous() for t in (ug, ud, us, ld, ls, la, wgd, wds, coupling, beta, s0, d0, a0))
        batch, length, width = ug.shape
        outputs = tuple(torch.empty_like(ug, dtype=torch.float32) for _ in range(3))
        _nmda_dendritic_fwd_kernel[(batch, triton.cdiv(width, 128))](
            *inputs[:10], *outputs, T=length, N=width, BLOCK_N=128,
            S0_ptr=inputs[10], D0_ptr=inputs[11], A0_ptr=inputs[12], HAS_INITIAL=True,
        )
        ctx.save_for_backward(*inputs, *outputs)
        return outputs[0], outputs[1], *(t[:, -1].contiguous() for t in outputs)

    @staticmethod
    def backward(ctx, grad_s, grad_d, grad_sf, grad_df, grad_af):
        ug, ud, us, ld, ls, la, wgd, wds, coupling, beta, s0, d0, a0, s, d, a = ctx.saved_tensors
        batch, length, width = ug.shape
        gs = torch.zeros_like(s) if grad_s is None else grad_s.contiguous()
        gd = torch.zeros_like(d) if grad_d is None else grad_d.contiguous()
        terminal = tuple(torch.zeros_like(s0) if g is None else g.contiguous()
                         for g in (grad_sf, grad_df, grad_af))
        du = tuple(torch.empty_like(ug, dtype=torch.float32) for _ in range(3))
        initial_grads = tuple(torch.empty_like(s0) for _ in range(3))
        partial = torch.empty(batch, 7, width, device=ug.device, dtype=torch.float32)
        _nmda_dendritic_bwd_kernel[(batch, triton.cdiv(width, 128))](
            ug, ud, us, s, d, a, gs, gd, ld, ls, la, wgd, wds, coupling, beta,
            *du, partial, T=length, N=width, BLOCK_N=128,
            S0_ptr=s0, D0_ptr=d0, A0_ptr=a0,
            GSF_ptr=terminal[0], GDF_ptr=terminal[1], GAF_ptr=terminal[2],
            GS0_ptr=initial_grads[0], GD0_ptr=initial_grads[1], GA0_ptr=initial_grads[2],
            HAS_INITIAL=True,
        )
        parameters = partial.sum(dim=0).unbind()
        return *(g.to(t.dtype) for g, t in zip(du, (ug, ud, us))), *parameters, *initial_grads
