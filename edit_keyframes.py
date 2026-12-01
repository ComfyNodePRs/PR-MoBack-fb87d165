"""Generate consistent keyframe edits and a MoBack-Turbo Task C manifest."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote, urlsplit

import requests

from pipelines.gemini_keyframes import edit_shot, plan_jobs, write_atomic


def config_value(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Set {name} before running keyframe editing")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    if settings.get("history", "full") not in ("full", "anchor"):
        parser.error("history must be full or anchor")
    base = config_value("GEMINI_BASE_URL").rstrip("/")
    url = urlsplit(base)
    if (
        url.scheme not in ("https", "http")
        or not url.netloc
        or url.query
        or url.fragment
        or url.username
    ):
        parser.error("GEMINI_BASE_URL must be an HTTP(S) API base URL including the API version")
    endpoint = f"{base}/models/{quote(config_value('GEMINI_MODEL'), safe='')}:generateContent"
    key = config_value("GEMINI_API_KEY")
    output = args.output.resolve()
    for shot in settings["shots"]:
        shot["source_video"] = str(Path(shot["source_video"]).resolve())
    jobs = plan_jobs(settings["shots"], output)
    output.mkdir(parents=True, exist_ok=True)
    spec = {"settings": settings, "endpoint": endpoint}
    state = output / "run.json"
    if state.exists() and json.loads(state.read_text()) != spec:
        parser.error(
            "The output directory contains another edit configuration; use a new directory"
        )
    write_atomic(state, json.dumps(spec, ensure_ascii=False, indent=2).encode())
    with requests.Session() as session:
        session.headers["x-goog-api-key"] = key
        for shot in settings["shots"]:
            edit_shot(session, endpoint, settings, shot, output)
    manifest = output / "task_c.jsonl"
    write_atomic(
        manifest, "".join(json.dumps(job, ensure_ascii=False) + "\n" for job in jobs).encode()
    )
    print(f"Task C manifest: {manifest}")


if __name__ == "__main__":
    main()
