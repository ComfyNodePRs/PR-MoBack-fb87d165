"""Load Turbo experts, the query conditioner, and the Wan VAE."""

import json

import torch
from accelerate import cpu_offload, init_empty_weights
from safetensors.torch import load_file

from .lora import merge_lightx2v, prepare_block_offload
from .query import Qwen3VLQueryConditioner, Qwen3VLQueryConditionerConfig
from .transformer import MoBackTransformer, WanT2VTransformer
from .vae import AutoencoderKLWan


def _place_query_model(model, device, *, low_vram=False):
    if not low_vram:
        return model.to(device=device)

    # Place the small modules (and optional vision tower) first. The decoder blocks must
    # never all visit CUDA together, including during initial placement.
    decoder = model.backbone.language_model.get_base_model()
    layers = decoder.layers
    decoder.layers = torch.nn.ModuleList()
    model.to(device=device)
    decoder.layers = layers
    for layer in layers:
        cpu_offload(layer, device, preload_module_classes=[type(layer).__name__])
    return model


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
    return _place_query_model(model, device, low_vram=getattr(args, "low_vram", False))


def resolve_t2v_conditioner(directory):
    """Locate the config dict and weights path inside a Stage-1 KD or Query conditioner directory."""
    if (directory / "query_contract.json").is_file():
        contract = json.loads((directory / "query_contract.json").read_text())
        if contract.get("conditioning_mode") != "query":
            raise ValueError("Expected a query conditioner contract")
        config = contract["query_config"]
        for name in ("query_conditioner.safetensors", "query_ema.safetensors"):
            candidate = directory / name
            if candidate.is_file():
                return config, candidate
        raise FileNotFoundError(
            f"No query_conditioner.safetensors or query_ema.safetensors found in {directory}"
        )
    cond_cfg = directory / "conditioner" / "conditioner_config.json"
    if cond_cfg.is_file():
        config = json.loads(cond_cfg.read_text())
        for candidate in (
            directory / "conditioner" / "conditioner.safetensors",
            directory / "ema.safetensors",
        ):
            if candidate.is_file():
                return config, candidate
        raise FileNotFoundError(f"No conditioner weights found in {directory}")
    raise FileNotFoundError(
        f"Expected query_contract.json or conditioner/conditioner_config.json in {directory}"
    )


def load_t2v_conditioner(conditioner_dir, qwen_path, device, *, low_vram=False):
    """Load the Stage-1 KD Qwen3-VL text-to-video conditioner without the vision tower."""
    raw_config, weights_path = resolve_t2v_conditioner(conditioner_dir)
    config = dict(
        raw_config,
        base_model_path=str(qwen_path),
        load_visual_backbone=False,
        attention_implementation="sdpa",
    )
    model = Qwen3VLQueryConditioner(
        Qwen3VLQueryConditionerConfig.from_dict(config), device="cpu", torch_dtype=torch.bfloat16
    )
    model.load_query_weights(load_file(str(weights_path)))
    model.eval().requires_grad_(False)
    return _place_query_model(model, device, low_vram=low_vram)


def _load_sharded_bf16(directory, model, device, *, offload=False):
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


def load_expert(directory, lora_path, device, *, offload=False):
    config = json.loads((directory / "config.json").read_text())
    with init_empty_weights():
        model = MoBackTransformer(config)
    _load_sharded_bf16(directory, model, device, offload=offload)
    if offload:
        prepare_block_offload(model, lora_path, device)
    else:
        merge_lightx2v(model, lora_path, strength=1.0, merge_dtype="float32")
    return model


def load_t2v_expert(directory, device, *, lora_path=None, offload=False):
    """Load a native Wan2.2-T2V-A14B expert with optional 4-step LoRA and async block offloading."""
    config = json.loads((directory / "config.json").read_text())
    with init_empty_weights():
        model = WanT2VTransformer(config)
    _load_sharded_bf16(directory, model, device, offload=offload)
    if offload:
        prepare_block_offload(model, lora_path, device)
    elif lora_path is not None:
        merge_lightx2v(model, lora_path, strength=1.0, merge_dtype="float32")
    return model


def load_vae(args, device):
    vae = AutoencoderKLWan.from_pretrained(str(args.vae)).to(device, torch.bfloat16).eval()
    vae.model.offload_cache = getattr(args, "offload_vae_cache", False)
    if device.type == "cuda":
        vae.model.enable_channels_last_3d()
    return vae
