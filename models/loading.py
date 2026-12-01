"""Load Turbo experts, the query conditioner, and the Wan VAE."""

import json

import torch
from accelerate import cpu_offload, init_empty_weights
from safetensors.torch import load_file

from .lora import merge_lightx2v, prepare_block_offload
from .query import Qwen3VLQueryConditioner, Qwen3VLQueryConditionerConfig
from .transformer import MoBackTransformer
from .vae import AutoencoderKLWan


def load_query(args, device):
    contract = json.loads((args.model / "query_contract.json").read_text())
    if contract["conditioning_mode"] != "query":
        raise ValueError("Expected a MoBack-Turbo model with query conditioning")
    config = dict(
        contract["query_config"],
        base_model_path=str(args.qwen),
        load_visual_backbone=True,
        attention_implementation="sdpa",
    )
    model = Qwen3VLQueryConditioner(
        Qwen3VLQueryConditionerConfig.from_dict(config), device="cpu", torch_dtype=torch.bfloat16
    )
    model.load_query_weights(load_file(str(args.model / "query_ema.safetensors")))
    model.eval().requires_grad_(False)
    if not getattr(args, "low_vram", False):
        return model.to(device=device)

    # Place the small modules and vision tower first. The decoder blocks must
    # never all visit CUDA together, including during initial placement.
    decoder = model.backbone.language_model.get_base_model()
    layers = decoder.layers
    decoder.layers = torch.nn.ModuleList()
    model.to(device=device)
    decoder.layers = layers
    for layer in layers:
        cpu_offload(layer, device, preload_module_classes=[type(layer).__name__])
    return model


def load_expert(directory, lora_path, device, *, offload=False):
    config = json.loads((directory / "config.json").read_text())
    with init_empty_weights():
        model = MoBackTransformer(config)
    index = directory / "diffusion_pytorch_model.safetensors.index.json"
    files = (
        sorted(set(json.loads(index.read_text())["weight_map"].values()))
        if index.is_file()
        else ["diffusion_pytorch_model.safetensors"]
    )
    target_device = "cpu" if offload else str(device)
    state = {}
    for filename in files:
        shard = load_file(str(directory / filename), device=target_device)
        for key, value in shard.items():
            state[key] = value if value.dtype == torch.bfloat16 else value.to(dtype=torch.bfloat16)
        del shard
    model.load_state_dict(state, assign=True, strict=True)
    del state
    model.eval().requires_grad_(False)
    if offload:
        prepare_block_offload(model, lora_path, device)
    else:
        merge_lightx2v(model, lora_path, strength=1.0, merge_dtype="float32")
    return model


def load_vae(args, device):
    vae = AutoencoderKLWan.from_pretrained(str(args.vae)).to(device, torch.bfloat16).eval()
    vae.model.offload_cache = getattr(args, "offload_vae_cache", False)
    if device.type == "cuda":
        vae.model.enable_channels_last_3d()
    return vae
