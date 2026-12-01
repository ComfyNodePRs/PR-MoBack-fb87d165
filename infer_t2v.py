"""Run Stage-1 aligned MLLM-DiT text-to-video generation on native Wan2.2-T2V-A14B."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wan",
        required=True,
        type=Path,
        help="Local Wan2.2-T2V-A14B directory (high_noise_model/, low_noise_model/, Wan2.1_VAE.pth)",
    )
    parser.add_argument(
        "--conditioner",
        required=True,
        type=Path,
        help="Stage-1 KD conditioner directory (e.g., weights/MoBack-Turbo/stage1_t2v)",
    )
    parser.add_argument(
        "--qwen", required=True, type=Path, help="Local Qwen3-VL-8B-Instruct directory"
    )
    parser.add_argument(
        "--vae",
        default=None,
        type=Path,
        help="Optional explicit path to Wan2.1_VAE.pth (defaults to <wan>/Wan2.1_VAE.pth)",
    )
    parser.add_argument(
        "--lora",
        default=None,
        type=Path,
        help="Optional directory of paired 4-step Wan2.2-Lightning LoRAs for fast 4-step T2V",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="JSONL manifest of T2V prompts")
    source.add_argument("--prompt", type=str, help="Single prompt string for quick T2V generation")
    parser.add_argument("--id", default="sample", help="Output stem when using --prompt")
    parser.add_argument("--negative-prompt", default="", help="Default negative prompt for CFG")
    parser.add_argument("--output", required=True, type=Path, help="Destination directory")
    parser.add_argument(
        "--sampler",
        choices=("unipc", "euler", "lightx2v"),
        default=None,
        help="Flow sampler (defaults to 'unipc', or 'lightx2v' when --lora is provided)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Denoising steps (defaults to 20 for unipc/euler, or 4 for lightx2v)",
    )
    parser.add_argument(
        "--shift",
        type=float,
        default=None,
        help="Flow timestep shift (defaults to 12.0 for unipc/euler, or 5.0 for lightx2v)",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help="Classifier-free guidance scale (defaults to 5.0, or 1.0 for lightx2v)",
    )
    parser.add_argument(
        "--boundary",
        type=float,
        default=0.875,
        help="Wan2.2 high/low-noise expert boundary fraction (default: 0.875)",
    )
    parser.add_argument("--height", type=int, default=512, help="Default video height (multiple of 16)")
    parser.add_argument("--width", type=int, default=512, help="Default video width (multiple of 16)")
    parser.add_argument("--num-frames", type=int, default=49, help="Default clip length (4k+1)")
    parser.add_argument("--fps", type=float, default=16.0, help="Default output FPS")
    parser.add_argument("--seed", type=int, default=2027, help="Default random seed")
    parser.add_argument(
        "--offload-dit",
        action="store_true",
        help="Keep expert weights in CPU RAM and stream one Transformer block at a time.",
    )
    parser.add_argument(
        "--low-vram",
        action="store_true",
        help="Stream both the Qwen decoder and DiT blocks from CPU RAM.",
    )
    parser.add_argument(
        "--offload-vae-cache",
        action="store_true",
        help="Keep VAE frame history in CPU RAM between chunks. Can be combined with --low-vram.",
    )
    args = parser.parse_args()

    from pipelines.t2v import run_t2v, validate_t2v

    if args.manifest is not None:
        jobs = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
        if not jobs:
            parser.error("the manifest is empty")
    else:
        jobs = [{"id": args.id, "prompt": args.prompt}]

    ids = set()
    for job in jobs:
        resolved = validate_t2v(job, args)
        name = resolved["id"]
        if name in ids or (args.output / (name + ".mp4")).exists():
            parser.error(f"duplicate job or existing output for {name}")
        ids.add(name)
    args.output.mkdir(parents=True, exist_ok=True)
    run_t2v(args, jobs)


if __name__ == "__main__":
    main()
