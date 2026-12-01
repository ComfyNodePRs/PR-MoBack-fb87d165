"""Plan Task C clips and edit a shot's keyframes with Gemini."""

import base64
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from video_io.video import read_video_frames, video_reader


def write_atomic(path, data):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_bytes(data)
    partial.replace(path)


def plan_jobs(shots, output):
    jobs = []
    shot_ids = set()
    for shot in shots:
        name = shot["id"]
        if (
            not isinstance(name, str)
            or not name
            or name in (".", "..")
            or Path(name).name != name
            or name in shot_ids
        ):
            raise ValueError(f"Invalid or duplicate shot id: {name}")
        shot_ids.add(name)
        source = Path(shot["source_video"]).resolve(strict=True)
        if not shot["instruction"].strip() or not shot["clips"]:
            raise ValueError(f"{name} requires an editing instruction and clips")
        with video_reader(str(source)) as reader:
            total = len(reader)
        for index, clip in enumerate(shot["clips"]):
            frames = clip["anchor_frame_indices"]
            start = clip["clip_start_frame"]
            count = clip["num_frames"]
            stride = clip.get("frame_stride", 1)
            if not all(type(v) is int for v in (start, count, stride, *frames)):
                raise ValueError(f"{name}: frame indices, counts and stride must be integers")
            end = start + (count - 1) * stride
            if start < 0 or count < 1 or (count - 1) % 4 or stride < 1 or end >= total:
                raise ValueError(
                    f"{name}: clip {index} does not fit the video or the Wan frame grid"
                )
            if (
                not 1 <= len(frames) <= 3
                or frames != sorted(set(frames))
                or any(f < start or f > end or (f - start) % stride for f in frames)
            ):
                raise ValueError(f"{name}: choose 1–3 increasing anchors on the sampled clip grid")
            jobs.append(
                dict(
                    id=f"{name}_{index:03d}",
                    task="C",
                    source_video=str(source),
                    prompt=shot.get("task_c_prompt", shot["instruction"]),
                    clip_start_frame=start,
                    num_frames=count,
                    frame_stride=stride,
                    anchor_frame_indices=frames,
                    reference_images=[
                        str(output / name / f"f{f:06d}" / "output.png") for f in frames
                    ],
                )
            )
    if not jobs:
        raise ValueError("Configure at least one shot and clip")
    return jobs


def frame_prompt(index, count, instruction):
    if index == 0:
        return (
            f"I will send {count} keyframes from one shot in order. Edit each with the "
            f"following instruction:\n\n{instruction}\n\nPreserve the composition, subject positions, "
            "and details unrelated to the edit. Apply the edit naturally to the whole frame. "
            "Here is frame 1. Return exactly one edited image."
        )
    return (
        f"Here is frame {index + 1} of the same shot. {instruction}\n"
        "Keep the background, lighting and editing style consistent with the previous edits. "
        "Return exactly one edited image."
    )


def edited_png(message, size):
    images = [
        part["inlineData"]
        for part in message["parts"]
        if not part.get("thought")
        and part.get("inlineData", {}).get("mimeType", "").startswith("image/")
    ]
    if len(images) != 1:
        raise ValueError("Expected one edited image in the model response")
    with Image.open(BytesIO(base64.b64decode(images[0]["data"], validate=True))) as image:
        if abs((image.width / image.height) / (size[0] / size[1]) - 1) > 0.04:
            raise ValueError(f"Edited frame aspect ratio changed: {size} to {image.size}")
        result = BytesIO()
        image.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(result, format="PNG")
        return result.getvalue()


def edit_shot(session, endpoint, settings, shot, output):
    frames = sorted({frame for clip in shot["clips"] for frame in clip["anchor_frame_indices"]})
    policy = settings.get("history", "full")
    history = []
    with video_reader(shot["source_video"]) as reader:
        for index, frame in enumerate(frames):
            folder = output / shot["id"] / f"f{frame:06d}"
            folder.mkdir(parents=True, exist_ok=True)
            source = Image.fromarray(
                read_video_frames(reader, [frame], len(reader), shot["source_video"])[0]
            )
            buffer = BytesIO()
            source.save(buffer, format="PNG")
            png = buffer.getvalue()
            prompt = frame_prompt(index, len(frames), shot["instruction"])
            user = {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {
                        "inlineData": {
                            "mimeType": "image/png",
                            "data": base64.b64encode(png).decode("ascii"),
                        }
                    },
                ],
            }
            cached = folder / "model.json"
            original = folder / "source.png"
            if cached.exists():
                if original.read_bytes() != png:
                    raise ValueError(
                        f"Source frame changed; choose a fresh output directory: {original}"
                    )
                model = json.loads(cached.read_text())
                edited = edited_png(model, source.size)
            else:
                write_atomic(original, png)
                config = {"responseModalities": ["TEXT", "IMAGE"]}
                if settings.get("image_config"):
                    config["imageConfig"] = settings["image_config"]
                response = session.post(
                    endpoint,
                    json={"contents": [*history, user], "generationConfig": config},
                    timeout=settings.get("timeout", 900),
                )
                response.raise_for_status()
                candidates = response.json().get("candidates", [])
                if not candidates or not candidates[0].get("content", {}).get("parts"):
                    raise ValueError(f"No image response for {shot['id']} frame {frame}")
                model = candidates[0]["content"]
                edited = edited_png(model, source.size)
                write_atomic(cached, json.dumps(model).encode())
            write_atomic(folder / "output.png", edited)
            # Replay the complete model content, including any native thought signatures.
            if policy == "full" or not history:
                history.extend([user, model])
            print(f"Ready: {folder / 'output.png'}", flush=True)
