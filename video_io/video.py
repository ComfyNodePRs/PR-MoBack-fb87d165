"""Frame-indexed video decoding and MP4 encoding."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from decord import VideoReader
from func_timeout import FunctionTimedOut, func_timeout

VIDEO_READER_TIMEOUT = 20


@contextmanager
def video_reader(path, num_threads=2):
    reader = VideoReader(path, num_threads=num_threads)
    try:
        yield reader
    finally:
        del reader


def get_video_reader_batch(video_reader, batch_index):
    frames = video_reader.get_batch(batch_index).asnumpy()
    return frames


def _validate_frame_indices(indices, total_frames):
    indices = np.asarray(indices)
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError("Frame indices must be a non-empty one-dimensional array")
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("Frame indices must use an integer dtype")
    indices = indices.astype(np.int64, copy=False)
    if int(indices.min()) < 0 or int(indices.max()) >= total_frames:
        raise IndexError(
            f"Frame indices [{int(indices.min())}, {int(indices.max())}] are outside "
            f"[0, {total_frames})"
        )
    return indices


def read_video_frames(reader, indices, total_frames, path, timeout=VIDEO_READER_TIMEOUT):
    indices = _validate_frame_indices(indices, total_frames)
    try:
        return func_timeout(
            timeout,
            get_video_reader_batch,
            args=(reader, indices),
        )
    except FunctionTimedOut as exc:
        raise ValueError(f"Read video timeout: {path}") from exc


def write_video(path, video, fps):
    import imageio.v2 as imageio

    # In-place scaling avoids allocating 5 full-video FP32 temporaries on GPU.
    frames = (
        video.clamp_(-1, 1)
        .add_(1.0)
        .mul_(127.5)
        .round_()
        .byte()
        .permute(0, 2, 3, 1)
        .contiguous()
        .cpu()
        .numpy()
    )
    # yuv444p preserves odd source dimensions after cropping native-resolution padding.
    pix_fmt = "yuv444p" if any(n % 2 for n in frames.shape[1:3]) else "yuv420p"
    with TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        with imageio.get_writer(
            staged,
            fps=fps,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            pixelformat=pix_fmt,
            ffmpeg_params=["-threads", "2", "-movflags", "+faststart"],
        ) as writer:
            for frame in frames:
                writer.append_data(frame)
        if not staged.is_file() or staged.stat().st_size == 0:
            raise RuntimeError("Video encoding produced an empty file")
        staged.rename(path)
