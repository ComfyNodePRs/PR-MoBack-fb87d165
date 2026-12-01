"""Layout and output fusion for native VSA; block selection/math stay upstream."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_tiled(
    X,
    MAP,
    Y,
    P,
    H,
    S0,
    S1,
    S2,
    D: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    r = tl.arange(0, 64)
    c = tl.arange(0, D)
    token = tl.load(MAP + tile * 64 + r).to(tl.int64)
    valid = token >= 0
    tok_safe = tl.where(valid, token, 0)
    x = tl.load(
        X + batch * S0 + tok_safe[:, None] * S1 + head * S2 + c[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    out = ((batch * H + head) * P + tile * 64) * D
    tl.store(Y + out + r[:, None] * D + c[None, :], x)


def pack(x, source, restore):
    b, _, h, d = x.shape
    p = source.numel()
    y = torch.empty((b, h, p, d), device=x.device, dtype=x.dtype)
    _pack_tiled[(p // 64, h, b)](x, source, y, p, h, x.stride(0), x.stride(1), x.stride(2), D=d)
    return y


@triton.jit
def _merge_tiled(
    F,
    C,
    G,
    MAP,
    Y,
    P,
    H,
    GS0,
    GS1,
    GS2,
    YS0,
    YS1,
    YS2,
    D: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    r = tl.arange(0, 64)
    c = tl.arange(0, D)

    token = tl.load(MAP + tile * 64 + r).to(tl.int64)
    valid = token >= 0
    tok_safe = tl.where(valid, token, 0)

    bh = batch * H + head
    f = tl.load(
        F + (bh * P + tile * 64 + r[:, None]) * D + c[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    coarse = tl.load(C + (bh * (P // 64) + tile) * D + c).to(tl.float32)
    g = tl.load(
        G + batch * GS0 + tok_safe[:, None] * GS1 + head * GS2 + c[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    # Match the upstream separate BF16 multiply followed by BF16 add.
    product = (g * coarse[None, :]).to(tl.bfloat16).to(tl.float32)
    res = (f + product).to(tl.bfloat16)
    tl.store(
        Y + batch * YS0 + tok_safe[:, None] * YS1 + head * YS2 + c[None, :],
        res,
        mask=valid[:, None],
    )


def merge(fine, coarse, gate, source, restore=None, *, inplace=False):
    b, l, h, d = gate.shape
    p = fine.shape[2]
    y = gate if inplace else torch.empty((b, l, h, d), device=gate.device, dtype=gate.dtype)
    _merge_tiled[(p // 64, h, b)](
        fine,
        coarse,
        gate,
        source,
        y,
        p,
        h,
        gate.stride(0),
        gate.stride(1),
        gate.stride(2),
        y.stride(0),
        y.stride(1),
        y.stride(2),
        D=d,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return y


@triton.jit
def _pack_mean(
    X,
    MAP,
    SIZES,
    PACKED,
    MEANS,
    P,
    H,
    S0,
    S1,
    S2,
    D: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    r = tl.arange(0, 64)
    c = tl.arange(0, D)
    token = tl.load(MAP + tile * 64 + r).to(tl.int64)
    valid = token >= 0
    tok_safe = tl.where(valid, token, 0)
    x = tl.load(
        X + batch * S0 + head * S2 + tok_safe[:, None] * S1 + c[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    bh = batch * H + head
    out = (bh * P + tile * 64) * D
    tl.store(PACKED + out + r[:, None] * D + c[None, :], x)
    count = tl.load(SIZES + tile).to(tl.float32)
    mean = tl.sum(x.to(tl.float32), axis=0) / count
    tl.store(MEANS + (bh * (P // 64) + tile) * D + c, mean.to(tl.bfloat16))


def pack_mean(x, layout):
    b, _, h, d = x.shape
    p = layout.source.numel()
    pk = torch.empty((b, h, p, d), device=x.device, dtype=x.dtype)
    means = torch.empty((b, h, p // 64, d), device=x.device, dtype=x.dtype)
    _pack_mean[(p // 64, h, b)](
        x,
        layout.source,
        layout.block_sizes,
        pk,
        means,
        p,
        h,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        D=d,
        num_warps=4,
    )
    return pk, means
