"""Turbo LoRA merging and double-buffered async per-block DiT offloading."""

from concurrent.futures import ThreadPoolExecutor

import torch
from safetensors.torch import load_file


def _adapter_pairs(model, path):
    weights = load_file(str(path), device="cpu")
    params = dict(model.named_parameters())
    pairs = []
    used = set()
    for key, down in weights.items():
        if not key.endswith(".lora_down.weight"):
            continue
        base = key.removesuffix(".lora_down.weight")
        upkey = base + ".lora_up.weight"
        up = weights[upkey]
        name = base.removeprefix("diffusion_model.") + ".weight"
        param = params[name]
        if (
            down.ndim != 2
            or up.ndim != 2
            or up.shape[1] != down.shape[0]
            or tuple(param.shape) != (up.shape[0], down.shape[1])
        ):
            raise ValueError("LoRA shape mismatch: " + name)
        alpha_key = base + ".alpha"
        scale = float(weights[alpha_key]) / down.shape[0] if alpha_key in weights else 1.0
        pairs.append((name, down, up, scale))
        used.update((key, upkey))
        if alpha_key in weights:
            used.add(alpha_key)
    if not pairs or used != set(weights):
        raise ValueError("Unconsumed LoRA weights: " + str(set(weights) - used))
    return pairs, len(used)


def _merge_fp32(param, down, up, scale, strength):
    with torch.autocast(device_type=param.device.type, enabled=False):
        delta = up.to(param.device, torch.float32, non_blocking=True) @ down.to(
            param.device, torch.float32, non_blocking=True
        )
        if scale != 1.0:
            delta.mul_(scale)
        if strength != 1.0:
            delta.mul_(strength)
        torch.add(param, delta, out=param)


@torch.no_grad()
def merge_lightx2v(model, path, strength=1.0, merge_dtype="model"):
    if merge_dtype not in ("model", "float32"):
        raise ValueError("Unknown LoRA merge dtype: " + merge_dtype)
    pairs, used = _adapter_pairs(model, path)
    for name, down, up, scale in pairs:
        param = model.get_parameter(name)
        if merge_dtype == "float32":
            _merge_fp32(param, down, up, scale, strength)
        else:
            delta = up.to(param.device, param.dtype) @ down.to(param.device, param.dtype)
            param.add_(delta * scale * strength)
    return dict(
        path=str(path), strength=strength, modules=len(pairs), tensors=used, merge_dtype=merge_dtype
    )


@torch.no_grad()
def prepare_block_offload(model, path, device):
    """Keep CPU block weights untouched (instant mmap load) and group pinned LoRA adapters by block."""
    for name, module in model.named_children():
        if name != "blocks":
            module.to(device)
    if path is None:
        model.block_adapters = None
        model.offload_blocks = [block.state_dict() for block in model.blocks]
        return
    pairs, _ = _adapter_pairs(model, path)
    adapters = [[] for _ in model.blocks]
    use_pin = device.type == "cuda"
    for name, down, up, scale in pairs:
        if name.startswith("blocks."):
            _, index, local_name = name.split(".", 2)
            # LoRA weights are tiny (~1% of model) — pinning them makes async H2D free.
            d_f32 = down.to(dtype=torch.float32).contiguous()
            u_f32 = up.to(dtype=torch.float32).contiguous()
            if use_pin:
                try:
                    d_f32 = d_f32.pin_memory()
                    u_f32 = u_f32.pin_memory()
                except RuntimeError:
                    use_pin = False
            adapters[int(index)].append((local_name, d_f32, u_f32, scale))
        else:
            _merge_fp32(model.get_parameter(name), down, up, scale, 1.0)
    model.block_adapters = adapters
    model.offload_blocks = [block.state_dict() for block in model.blocks]


def run_offloaded_block(block, adapters, inputs):
    device = inputs[0].device
    state = {
        name: tensor.to(device, non_blocking=True) for name, tensor in block.state_dict().items()
    }
    for name, down, up, scale in adapters:
        _merge_fp32(state[name], down, up, scale, 1.0)
    return torch.func.functional_call(block, state, inputs, strict=True)


def run_offloaded_blocks(
    blocks,
    offload_states,
    block_adapters,
    hidden_states,
    modulation,
    context,
    rope_freqs,
    vsa_layout,
    target_slice,
):
    """Stream CPU blocks onto GPU using 2-slot static GPU buffers + 2-slot pinned host staging.

    - Zero upfront 28 GB pinning delay (instant load, only 2x 1-block pinned staging = ~1.4 GB RAM)
    - Zero per-block GPU malloc or cross-stream allocator fragmentation (static 2-slot GPU pool)
    - Overlaps CPU->pinned memcpy + pinned->GPU DMA + FP32 LoRA merge with previous block compute
    """
    device = hidden_states.device
    num_blocks = len(blocks)
    last_index = num_blocks - 1

    if device.type != "cuda" or num_blocks == 0:
        for index, block in enumerate(blocks):
            prune_slice = target_slice if index == last_index else None
            state = {k: v.to(device, non_blocking=True) for k, v in offload_states[index].items()}
            if block_adapters is not None:
                for local_name, down, up, scale in block_adapters[index]:
                    _merge_fp32(state[local_name], down, up, scale, 1.0)
            hidden_states = torch.func.functional_call(
                block,
                state,
                (hidden_states, modulation, context, rope_freqs, vsa_layout, prune_slice),
                strict=True,
            )
            del state
        return hidden_states

    # Allocate 2 static GPU slots on the compute stream (zero cross-stream fragmentation)
    # and 2 reusable pinned host staging slots (~1.4 GB total host RAM).
    template = offload_states[0]
    gpu_slots = [
        {k: torch.empty(v.shape, dtype=v.dtype, device=device) for k, v in template.items()}
        for _ in range(2)
    ]
    try:
        host_slots = [
            {k: torch.empty(v.shape, dtype=v.dtype, device="cpu", pin_memory=True) for k, v in template.items()}
            for _ in range(2)
        ]
    except RuntimeError:
        host_slots = None

    copy_stream = torch.cuda.Stream(device=device)
    compute_stream = torch.cuda.current_stream(device=device)
    gpu_ready = [torch.cuda.Event(), torch.cuda.Event()]
    gpu_done = [torch.cuda.Event(), torch.cuda.Event()]
    dma_done = [torch.cuda.Event(), torch.cuda.Event()]

    @torch.inference_mode()
    def _stage_host(block_idx, slot):
        if block_idx >= 2:
            dma_done[slot].synchronize()
        src = offload_states[block_idx]
        dst = host_slots[slot]
        for k, v in src.items():
            dst[k].copy_(v)

    def _enqueue_gpu(block_idx, slot, src_dict):
        with torch.cuda.stream(copy_stream):
            if block_idx >= 2:
                copy_stream.wait_event(gpu_done[slot])
            dst = gpu_slots[slot]
            for k, v in src_dict.items():
                dst[k].copy_(v, non_blocking=True)
            dma_done[slot].record(copy_stream)
            if block_adapters is not None:
                for local_name, down, up, scale in block_adapters[block_idx]:
                    _merge_fp32(dst[local_name], down, up, scale, 1.0)
            gpu_ready[slot].record(copy_stream)

    if host_slots is not None:
        with ThreadPoolExecutor(max_workers=1) as pool:
            # Stage block 0 synchronously, kick off its H2D DMA, and immediately stage block 1 in background.
            _stage_host(0, 0)
            _enqueue_gpu(0, 0, host_slots[0])
            pending_future = pool.submit(_stage_host, 1, 1) if num_blocks > 1 else None

            for index, block in enumerate(blocks):
                slot = index & 1
                next_idx = index + 1
                if next_idx < num_blocks:
                    # Wait for background host staging of next_idx (almost always already done!)
                    # then kick off its async GPU DMA + LoRA merge on copy_stream.
                    pending_future.result()
                    next_slot = next_idx & 1
                    _enqueue_gpu(next_idx, next_slot, host_slots[next_slot])
                    if next_idx + 1 < num_blocks:
                        pending_future = pool.submit(_stage_host, next_idx + 1, (next_idx + 1) & 1)
                    else:
                        pending_future = None

                compute_stream.wait_event(gpu_ready[slot])
                prune_slice = target_slice if index == last_index else None
                inputs = (hidden_states, modulation, context, rope_freqs, vsa_layout, prune_slice)
                hidden_states = torch.func.functional_call(block, gpu_slots[slot], inputs, strict=True)
                gpu_done[slot].record(compute_stream)
                del inputs

            compute_stream.wait_stream(copy_stream)
    else:
        _enqueue_gpu(0, 0, offload_states[0])
        for index, block in enumerate(blocks):
            slot = index & 1
            if index + 1 < num_blocks:
                _enqueue_gpu(index + 1, (index + 1) & 1, offload_states[index + 1])
            compute_stream.wait_event(gpu_ready[slot])
            prune_slice = target_slice if index == last_index else None
            inputs = (hidden_states, modulation, context, rope_freqs, vsa_layout, prune_slice)
            hidden_states = torch.func.functional_call(block, gpu_slots[slot], inputs, strict=True)
            gpu_done[slot].record(compute_stream)
            del inputs
        compute_stream.wait_stream(copy_stream)

    del gpu_slots, host_slots
    return hidden_states
