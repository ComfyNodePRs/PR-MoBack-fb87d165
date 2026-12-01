"""Segment-aware packing around native FastVideo VSA (4x4x4 tiles).

No mandatory condition edges, local windows, or alternate dense implementation.
Q/K have already received the model's original RoPE before entering this module.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

import torch


@dataclass(frozen=True)
class VSALayout:
    order: torch.Tensor
    padded_positions: torch.Tensor
    restore: torch.Tensor
    block_sizes: torch.Tensor
    source: torch.Tensor
    segment_shapes: tuple = ()


@lru_cache(maxsize=8)
def build_vsa_layout(segment_shapes, device):
    """Each shape is an independent (T,H,W) grid, including each ref image."""
    order, positions, sizes = [], [], []
    offset = 0
    # Build integer metadata on CPU; transfer only the completed arrays.
    for time, height, width in segment_shapes:
        if min(time, height, width) <= 0:
            raise ValueError("VSA segments must be nonempty grids")
        grid = torch.arange(time * height * width).reshape(time, height, width) + offset
        for t in range(0, time, 4):
            for h in range(0, height, 4):
                for w in range(0, width, 4):
                    block = grid[t : t + 4, h : h + 4, w : w + 4].flatten()
                    positions.append(torch.arange(block.numel()) + len(sizes) * 64)
                    order.append(block)
                    sizes.append(block.numel())
        offset += time * height * width
    order = torch.cat(order).to(device)
    positions = torch.cat(positions).to(device)
    source = torch.full((len(sizes) * 64,), -1, dtype=torch.int32, device=device)
    source[positions] = order.to(torch.int32)
    return VSALayout(
        order,
        positions,
        positions[torch.argsort(order)],
        torch.tensor(sizes, dtype=torch.int32, device=device),
        source,
        tuple(segment_shapes),
    )


def head_limit(batch, head_dim, layout):
    # All packed layout and sparse attention kernels use 64-bit pointer offsets.
    return 1 << 20


def segmented_vsa(q, k, v, gate, layout, sparsity):
    """Validated fused default; input [batch, sequence, local_heads, head_dim]."""
    return segmented_vsa_fused(q, k, v, gate, layout, sparsity)


def segmented_vsa_fused(q, k, v, gate, layout, sparsity):
    """Same native VSA, with fused layout transforms and output merge."""
    if not 0 <= sparsity < 1:
        raise ValueError("VSA sparsity must be in [0, 1)")
    if q.shape[-1] not in (64, 128) or not q.is_cuda:
        raise ValueError("Native VSA requires CUDA-compatible hardware and head dim 64/128")
    if any(x.dtype != torch.bfloat16 for x in (q, k, v, gate)):
        raise ValueError("Native VSA requires BF16 inputs")
    if q.shape[1] != layout.order.numel():
        raise ValueError("VSA layout does not match sequence length")
    from .vsa_layout import pack_mean, merge

    packed, means = zip(*(pack_mean(x, layout) for x in (q, k, v)))
    fine, coarse = attend_packed(packed, means, layout, sparsity)
    return merge(fine, coarse, gate, layout.source, layout.restore)


def attend_packed(packed, means, layout, sparsity):
    from .fastvideo.fused_compress_topk import sparse_block_indices
    from .fastvideo.block_sparse_attn import triton_block_sparse_attn_forward

    scores = torch.matmul(means[0], means[1].transpose(-2, -1))
    scores.mul_(packed[0].shape[-1] ** -0.5)
    blocks = layout.block_sizes.numel()
    topk = max(1, min(math.ceil((1 - sparsity) * blocks), blocks))
    indices, counts, packed_vbs = sparse_block_indices(scores, topk, vbs=layout.block_sizes)
    probs = scores.softmax(-1)
    del scores
    coarse = torch.matmul(probs, means[2])
    del probs
    fine, _ = triton_block_sparse_attn_forward(
        *packed, indices, counts, layout.block_sizes, packed_vbs=packed_vbs, return_lse=False
    )
    del indices, counts
    return fine, coarse
