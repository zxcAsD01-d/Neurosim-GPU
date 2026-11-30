"""Extracted NMDA Triton forward/backward kernels; no external project imports."""
import torch
import triton
import triton.language as tl

@triton.jit
def _nmda_dendritic_fwd_kernel(
    UG_ptr, UD_ptr, US_ptr,
    LAMD_ptr, LAMS_ptr, LAMA_ptr, WGD_ptr, WDS_ptr, COUP_ptr, BETA_ptr,
    S_out_ptr, D_out_ptr, A_out_ptr,
    T: tl.constexpr, N: tl.constexpr, BLOCK_N: tl.constexpr,
    S0_ptr=None, D0_ptr=None, A0_ptr=None, HAS_INITIAL: tl.constexpr = False,
):
    b = tl.program_id(0)
    nb = tl.program_id(1)
    offs = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N

    lam_d = tl.load(LAMD_ptr + offs, mask=mask, other=0.5).to(tl.float32)
    lam_s = tl.load(LAMS_ptr + offs, mask=mask, other=0.5).to(tl.float32)
    lam_a = tl.load(LAMA_ptr + offs, mask=mask, other=0.9).to(tl.float32)
    w_gd = tl.load(WGD_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w_ds = tl.load(WDS_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    coup = tl.load(COUP_ptr + offs, mask=mask, other=0.5).to(tl.float32)
    beta = tl.load(BETA_ptr + offs, mask=mask, other=0.1).to(tl.float32)

    s = tl.zeros((BLOCK_N,), dtype=tl.float32)
    d = tl.zeros((BLOCK_N,), dtype=tl.float32)
    a = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if HAS_INITIAL:
        s = tl.load(S0_ptr + b * N + offs, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(D0_ptr + b * N + offs, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(A0_ptr + b * N + offs, mask=mask, other=0.0).to(tl.float32)

    base = b * T * N
    for t in range(T):
        idx = base + t * N + offs
        ug = tl.load(UG_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        ud = tl.load(UD_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        us = tl.load(US_ptr + idx, mask=mask, other=0.0).to(tl.float32)

        g = tl.sigmoid(ug + w_gd * d)
        # tanh(x) = 2*sigmoid(2x) - 1
        zd = 2.0 * tl.sigmoid(2.0 * (ud + w_ds * s)) - 1.0
        d_new = lam_d * d + (1.0 - lam_d) * (g * zd)

        xs = us + coup * d_new - beta * a
        silu_xs = xs * tl.sigmoid(xs)
        s_new = lam_s * s + (1.0 - lam_s) * silu_xs
        a_new = lam_a * a + (1.0 - lam_a) * tl.sigmoid(s_new)

        tl.store(S_out_ptr + idx, s_new, mask=mask)
        tl.store(D_out_ptr + idx, d_new, mask=mask)
        tl.store(A_out_ptr + idx, a_new, mask=mask)
        s, d, a = s_new, d_new, a_new


@triton.jit
def _nmda_dendritic_bwd_kernel(
    UG_ptr, UD_ptr, US_ptr,
    S_ptr, D_ptr, A_ptr,
    GS_ptr, GD_ptr,
    LAMD_ptr, LAMS_ptr, LAMA_ptr, WGD_ptr, WDS_ptr, COUP_ptr, BETA_ptr,
    DUG_ptr, DUD_ptr, DUS_ptr,
    DP_ptr,  # [B, 7, N] partial param grads reduced over B outside
    T: tl.constexpr, N: tl.constexpr, BLOCK_N: tl.constexpr,
    S0_ptr=None, D0_ptr=None, A0_ptr=None,
    GSF_ptr=None, GDF_ptr=None, GAF_ptr=None,
    GS0_ptr=None, GD0_ptr=None, GA0_ptr=None,
    HAS_INITIAL: tl.constexpr = False,
):
    b = tl.program_id(0)
    nb = tl.program_id(1)
    offs = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N

    lam_d = tl.load(LAMD_ptr + offs, mask=mask, other=0.5).to(tl.float32)
    lam_s = tl.load(LAMS_ptr + offs, mask=mask, other=0.5).to(tl.float32)
    lam_a = tl.load(LAMA_ptr + offs, mask=mask, other=0.9).to(tl.float32)
    w_gd = tl.load(WGD_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w_ds = tl.load(WDS_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    coup = tl.load(COUP_ptr + offs, mask=mask, other=0.5).to(tl.float32)
    beta = tl.load(BETA_ptr + offs, mask=mask, other=0.1).to(tl.float32)

    ds_next = tl.zeros((BLOCK_N,), dtype=tl.float32)
    dd_next = tl.zeros((BLOCK_N,), dtype=tl.float32)
    da_next = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if HAS_INITIAL:
        ds_next = tl.load(GSF_ptr + b * N + offs, mask=mask, other=0.0).to(tl.float32)
        dd_next = tl.load(GDF_ptr + b * N + offs, mask=mask, other=0.0).to(tl.float32)
        da_next = tl.load(GAF_ptr + b * N + offs, mask=mask, other=0.0).to(tl.float32)

    g_lamd = tl.zeros((BLOCK_N,), dtype=tl.float32)
    g_lams = tl.zeros((BLOCK_N,), dtype=tl.float32)
    g_lama = tl.zeros((BLOCK_N,), dtype=tl.float32)
    g_wgd = tl.zeros((BLOCK_N,), dtype=tl.float32)
    g_wds = tl.zeros((BLOCK_N,), dtype=tl.float32)
    g_coup = tl.zeros((BLOCK_N,), dtype=tl.float32)
    g_beta = tl.zeros((BLOCK_N,), dtype=tl.float32)

    base = b * T * N
    for step in range(T):
        t = T - 1 - step
        idx = base + t * N + offs
        ug = tl.load(UG_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        ud = tl.load(UD_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        us = tl.load(US_ptr + idx, mask=mask, other=0.0).to(tl.float32)

        s_cur = tl.load(S_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        d_cur = tl.load(D_ptr + idx, mask=mask, other=0.0).to(tl.float32)

        if t > 0:
            pidx = base + (t - 1) * N + offs
            s_prev = tl.load(S_ptr + pidx, mask=mask, other=0.0).to(tl.float32)
            d_prev = tl.load(D_ptr + pidx, mask=mask, other=0.0).to(tl.float32)
            a_prev = tl.load(A_ptr + pidx, mask=mask, other=0.0).to(tl.float32)
        else:
            s_prev = tl.zeros((BLOCK_N,), dtype=tl.float32)
            d_prev = tl.zeros((BLOCK_N,), dtype=tl.float32)
            a_prev = tl.zeros((BLOCK_N,), dtype=tl.float32)
            if HAS_INITIAL:
                s_prev = tl.load(S0_ptr + b * N + offs, mask=mask, other=0.0).to(tl.float32)
                d_prev = tl.load(D0_ptr + b * N + offs, mask=mask, other=0.0).to(tl.float32)
                a_prev = tl.load(A0_ptr + b * N + offs, mask=mask, other=0.0).to(tl.float32)

        # Recompute local activations in registers
        g = tl.sigmoid(ug + w_gd * d_prev)
        zd = 2.0 * tl.sigmoid(2.0 * (ud + w_ds * s_prev)) - 1.0
        xs = us + coup * d_cur - beta * a_prev
        sig_xs = tl.sigmoid(xs)
        silu_xs = xs * sig_xs
        dsilu = sig_xs * (1.0 + xs * (1.0 - sig_xs))
        sig_s = tl.sigmoid(s_cur)

        # Total gradient into a_cur, s_cur, d_cur
        da_cur = da_next
        g_lama += da_cur * (a_prev - sig_s)
        ds_from_a = da_cur * (1.0 - lam_a) * sig_s * (1.0 - sig_s)
        da_prev_from_a = da_cur * lam_a

        ds_cur = tl.load(GS_ptr + idx, mask=mask, other=0.0).to(tl.float32) + ds_next + ds_from_a
        g_lams += ds_cur * (s_prev - silu_xs)
        dxs = ds_cur * (1.0 - lam_s) * dsilu
        ds_prev_from_s = ds_cur * lam_s

        tl.store(DUS_ptr + idx, dxs, mask=mask)
        g_coup += dxs * d_cur
        g_beta += dxs * (-a_prev)
        da_prev = da_prev_from_a + dxs * (-beta)

        dd_cur = tl.load(GD_ptr + idx, mask=mask, other=0.0).to(tl.float32) + dd_next + dxs * coup
        g_lamd += dd_cur * (d_prev - g * zd)
        dgz = dd_cur * (1.0 - lam_d)
        dug = dgz * zd * g * (1.0 - g)
        dud = dgz * g * (1.0 - zd * zd)

        tl.store(DUG_ptr + idx, dug, mask=mask)
        tl.store(DUD_ptr + idx, dud, mask=mask)

        g_wgd += dug * d_prev
        g_wds += dud * s_prev

        dd_next = dd_cur * lam_d + dug * w_gd
        ds_next = ds_prev_from_s + dud * w_ds
        da_next = da_prev

    pbase = b * 7 * N
    tl.store(DP_ptr + pbase + 0 * N + offs, g_lamd, mask=mask)
    tl.store(DP_ptr + pbase + 1 * N + offs, g_lams, mask=mask)
    tl.store(DP_ptr + pbase + 2 * N + offs, g_lama, mask=mask)
    tl.store(DP_ptr + pbase + 3 * N + offs, g_wgd, mask=mask)
    tl.store(DP_ptr + pbase + 4 * N + offs, g_wds, mask=mask)
    tl.store(DP_ptr + pbase + 5 * N + offs, g_coup, mask=mask)
    tl.store(DP_ptr + pbase + 6 * N + offs, g_beta, mask=mask)
    if HAS_INITIAL:
        tl.store(GS0_ptr + b * N + offs, ds_next, mask=mask)
        tl.store(GD0_ptr + b * N + offs, dd_next, mask=mask)
        tl.store(GA0_ptr + b * N + offs, da_next, mask=mask)


class TritonNMDADendriticScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ug, ud, us, lam_d, lam_s, lam_a, w_gd, w_ds, coup, beta):
        B, T, N = ug.shape
        ug_c, ud_c, us_c = ug.contiguous(), ud.contiguous(), us.contiguous()
        s_out = torch.empty((B, T, N), device=ug.device, dtype=torch.float32)
        d_out = torch.empty((B, T, N), device=ug.device, dtype=torch.float32)
        a_out = torch.empty((B, T, N), device=ug.device, dtype=torch.float32)
        BLOCK_N = 128
        grid = (B, triton.cdiv(N, BLOCK_N))
        _nmda_dendritic_fwd_kernel[grid](
            ug_c, ud_c, us_c,
            lam_d.contiguous(), lam_s.contiguous(), lam_a.contiguous(),
            w_gd.contiguous(), w_ds.contiguous(), coup.contiguous(), beta.contiguous(),
            s_out, d_out, a_out,
            T=T, N=N, BLOCK_N=BLOCK_N,
        )
        ctx.save_for_backward(ug_c, ud_c, us_c, s_out, d_out, a_out, lam_d, lam_s, lam_a, w_gd, w_ds, coup, beta)
        return s_out, d_out

    @staticmethod
    def backward(ctx, grad_s, grad_d):
        ug, ud, us, s_out, d_out, a_out, lam_d, lam_s, lam_a, w_gd, w_ds, coup, beta = ctx.saved_tensors
        B, T, N = ug.shape
        gs = grad_s.contiguous() if grad_s is not None else torch.zeros_like(s_out)
        gd = grad_d.contiguous() if grad_d is not None else torch.zeros_like(d_out)
        dug = torch.empty_like(ug, dtype=torch.float32)
        dud = torch.empty_like(ud, dtype=torch.float32)
        dus = torch.empty_like(us, dtype=torch.float32)
        dp = torch.empty((B, 7, N), device=ug.device, dtype=torch.float32)
        BLOCK_N = 128
        grid = (B, triton.cdiv(N, BLOCK_N))
        _nmda_dendritic_bwd_kernel[grid](
            ug, ud, us, s_out, d_out, a_out, gs, gd,
            lam_d, lam_s, lam_a, w_gd, w_ds, coup, beta,
            dug, dud, dus, dp,
            T=T, N=N, BLOCK_N=BLOCK_N,
        )
        dp_sum = dp.sum(dim=0)
        return (
            dug.to(ug.dtype), dud.to(ud.dtype), dus.to(us.dtype),
            dp_sum[0], dp_sum[1], dp_sum[2], dp_sum[3], dp_sum[4], dp_sum[5], dp_sum[6],
        )
