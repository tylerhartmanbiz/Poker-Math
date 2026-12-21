"""ffmpeg frame sampler: yields (t_seconds, BGR uint8 array 720x1280) at a fixed fps."""
from __future__ import annotations
import subprocess, numpy as np

W, H = 1280, 720


def _decode(path, start, end, fps, hw):
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    vf = f"fps={fps},scale={W}:{H}"
    if hw:      # the Mac's media engine: pixel-identical to software decoding; only the sampled frames are copied back
        cmd += ["-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld"]
        vf = f"fps={fps},hwdownload,format=nv12,scale={W}:{H}"
    # only 2 pictures a second are used: pictures that no other picture refers to (B-frames) need no decoding. The sampled
    # picture then is the reference picture just before, under 0.1 s earlier, and those are the better encoded ones.
    cmd += ["-skip_frame", "noref", "-ss", str(start)]
    if end is not None:
        cmd += ["-t", str(end - start)]
    cmd += ["-i", str(path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE if hw else None, bufsize=W * H * 3 * 4)
    n = W * H * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                if p.wait() != 0:      # a decoder that died must not look like the end of the video
                    raise RuntimeError(f"ffmpeg stopped early (code {p.returncode}) in {path}")
                return
            yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    finally:
        p.kill()
        p.wait()


def iter_frames(path, start=0.0, end=None, fps=2.0, hwaccel=False):
    i = 0
    if hwaccel:
        try:
            for fr in _decode(path, start, end, fps, True):
                yield start + i / fps, fr
                i += 1
            return
        except RuntimeError as e:
            print(f"media engine gave up at {start + i / fps:.1f}s, continuing in software: {e}", flush=True)
    for fr in _decode(path, start + i / fps, end, fps, False):
        yield start + i / fps, fr
        i += 1
