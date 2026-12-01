"""Single-GPU Stage-1 aligned MLLM-DiT text-to-video inference on native Wan2.2-T2V-A14B."""

import gc
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from models.loading import load_t2v_conditioner, load_t2v_expert, load_vae, resolve_t2v_conditioner
from video_io.video import write_video

from .sampler import build_t2v_scheduler


def _resolve_lora_file(lora_dir, branch):
    if lora_dir is None:
        return None
    exact = lora_dir / f"{branch}_noise_model.safetensors"
    if exact.is_file():
        return exact
    matches = sorted(lora_dir.glob(f"*{branch}_noise*.safetensors"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"Expected {exact.name} (or a unique *{branch}_noise*.safetensors) in {lora_dir}"
    )


def resolve_job(job, args):
    """Merge per-job overrides with CLI defaults and validate all fields."""
    if not isinstance(job.get("id"), str) or not job["id"] or Path(job["id"]).name != job["id"]:
        raise ValueError("id must be a nonempty filename")
    if not isinstance(job.get("prompt"), str):
        raise ValueError("Each T2V job requires a prompt string")

    has_lora = getattr(args, "lora", None) is not None
    default_sampler = args.sampler or ("lightx2v" if has_lora else "unipc")
    default_steps = args.steps if args.steps is not None else (4 if default_sampler == "lightx2v" else 20)
    default_shift = args.shift if args.shift is not None else (5.0 if default_sampler == "lightx2v" else 12.0)
    default_cfg = (
        args.guidance_scale
        if args.guidance_scale is not None
        else (1.0 if default_sampler == "lightx2v" else 5.0)
    )

    sampler = str(job.get("sampler", default_sampler)).lower()
    if sampler not in ("unipc", "euler", "lightx2v"):
        raise ValueError(f"Unsupported sampler {sampler!r}; choose 'unipc', 'euler', or 'lightx2v'")
    steps = int(job.get("steps", 4 if sampler == "lightx2v" and "steps" not in job else default_steps))
    if steps < 1 or (sampler == "lightx2v" and steps != 4):
        raise ValueError("steps must be positive (and 4 when sampler='lightx2v')")
    shift = float(job.get("shift", default_shift))
    if shift <= 0:
        raise ValueError("shift must be positive")
    guidance_scale = float(job.get("guidance_scale", default_cfg))
    if guidance_scale < 1.0:
        raise ValueError("guidance_scale must be >= 1.0")
    height = int(job.get("height", args.height))
    width = int(job.get("width", args.width))
    if height <= 0 or width <= 0 or height % 16 or width % 16:
        raise ValueError("height and width must be positive multiples of 16")
    num_frames = int(job.get("num_frames", args.num_frames))
    if num_frames < 1 or (num_frames - 1) % 4:
        raise ValueError("num_frames must have the form 4k+1 for the Wan VAE")
    fps = float(job.get("fps", args.fps))
    if fps <= 0:
        raise ValueError("fps must be positive")
    negative_prompt = str(job.get("negative_prompt", args.negative_prompt))
    seed = int(job.get("seed", args.seed))
    return dict(
        id=job["id"],
        prompt=job["prompt"],
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        num_frames=num_frames,
        fps=fps,
        seed=seed,
        sampler=sampler,
        steps=steps,
        shift=shift,
        guidance_scale=guidance_scale,
    )


def validate_t2v(job, args):
    return resolve_job(job, args)


@torch.inference_mode()
def run_t2v(args, jobs):
    vae_path = args.vae if args.vae is not None else args.wan / "Wan2.1_VAE.pth"
    high_dir = args.wan / "high_noise_model"
    low_dir = args.wan / "low_noise_model"
    resolve_t2v_conditioner(args.conditioner)
    high_lora = _resolve_lora_file(args.lora, "high")
    low_lora = _resolve_lora_file(args.lora, "low")
    for path in (args.qwen, vae_path, high_dir / "config.json", low_dir / "config.json"):
        if not path.exists():
            raise FileNotFoundError(path)
    if not 0.0 < args.boundary < 1.0:
        raise ValueError("boundary must lie strictly inside (0, 1)")

    resolved_jobs = [resolve_job(job, args) for job in jobs]
    device = torch.device("cuda", 0)
    low_cfg = json.loads((low_dir / "config.json").read_text())
    in_dim = int(low_cfg.get("in_dim", 16))
    offload_dit = getattr(args, "offload_dit", False) or getattr(args, "low_vram", False)
    threshold = float(args.boundary) * 1000.0

    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Phase 1: Stage-1 KD Qwen3-VL text conditioning (vision tower omitted)
        print("Loading Stage-1 Qwen3-VL T2V conditioner", flush=True)
        conditioner = load_t2v_conditioner(
            args.conditioner,
            args.qwen,
            device,
            low_vram=getattr(args, "low_vram", False),
        )
        states = []
        for job in resolved_jobs:
            print(f"Encoding prompt for {job['id']}", flush=True)
            use_cfg = job["guidance_scale"] != 1.0
            prompts = [job["negative_prompt"], job["prompt"]] if use_cfg else [job["prompt"]]
            contexts = conditioner(prompts, task="video").bfloat16().cpu()
            latent_shape = (
                1,
                in_dim,
                (job["num_frames"] - 1) // 4 + 1,
                job["height"] // 8,
                job["width"] // 8,
            )
            latent = torch.randn(
                latent_shape,
                device=device,
                dtype=torch.float32,
                generator=torch.Generator(device=device).manual_seed(job["seed"]),
            ).cpu()
            scheduler = build_t2v_scheduler(job["sampler"], job["steps"], job["shift"], device)
            high_steps = [t for t in scheduler.timesteps if float(t.item()) >= threshold]
            low_steps = [t for t in scheduler.timesteps if float(t.item()) < threshold]
            states.append(
                dict(
                    job=job,
                    use_cfg=use_cfg,
                    contexts=contexts,
                    latent=latent,
                    scheduler=scheduler,
                    high_steps=high_steps,
                    low_steps=low_steps,
                )
            )
        del conditioner
        gc.collect()
        torch.cuda.empty_cache()

        # Phase 2 & 3: Native Wan2.2-T2V-A14B high-noise and low-noise experts
        for branch, expert_dir, lora_path, step_key in (
            ("high", high_dir, high_lora, "high_steps"),
            ("low", low_dir, low_lora, "low_steps"),
        ):
            if not any(state[step_key] for state in states):
                continue
            print(f"Sampling with the {branch}-noise Wan2.2-T2V expert", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            model = load_t2v_expert(
                expert_dir,
                device,
                lora_path=lora_path,
                offload=offload_dit,
            )
            for state in states:
                steps = state[step_key]
                if not steps:
                    continue
                job = state["job"]
                latent = state["latent"].to(device)
                contexts = state["contexts"].to(device)
                scheduler = state["scheduler"]
                use_cfg = state["use_cfg"]
                cfg_scale = job["guidance_scale"]
                for idx, t in enumerate(steps, 1):
                    if use_cfg:
                        latent_in = torch.cat([latent, latent], dim=0).bfloat16()
                        pred = model(latent_in, t.expand(2), contexts).float()
                        neg_pred, pos_pred = pred.chunk(2, dim=0)
                        velocity = neg_pred + cfg_scale * (pos_pred - neg_pred)
                        del latent_in, pred, neg_pred, pos_pred
                    else:
                        velocity = model(latent.bfloat16(), t.expand(1), contexts).float()
                    latent = scheduler.step(velocity, t, latent, return_dict=False)[0]
                    del velocity
                    if not torch.isfinite(latent).all():
                        raise FloatingPointError(
                            f"Nonfinite latents for {job['id']} at {branch}-noise step {idx}"
                        )
                state["latent"] = latent.cpu()
                del latent, contexts
            del model
        for state in states:
            del state["contexts"]
        gc.collect()
        torch.cuda.empty_cache()

        # Phase 4: Decode and save all generated videos
        vae_args = SimpleNamespace(
            vae=vae_path,
            offload_vae_cache=getattr(args, "offload_vae_cache", False),
        )
        vae = load_vae(vae_args, device)
        for state in states:
            job = state["job"]
            latent = state["latent"].to(device)
            video = vae.decode(latent.bfloat16()).sample[0].permute(1, 0, 2, 3).float()
            del latent
            expected_shape = (job["num_frames"], 3, job["height"], job["width"])
            if video.shape != expected_shape or not torch.isfinite(video).all():
                raise RuntimeError(
                    f"Invalid decoded video shape {tuple(video.shape)} (expected {expected_shape})"
                )
            output = args.output / (job["id"] + ".mp4")
            write_video(output, video, job["fps"])
            print(f"Saved {output}", flush=True)
            del video
            state["latent"] = None
        del vae
        gc.collect()
        torch.cuda.empty_cache()
