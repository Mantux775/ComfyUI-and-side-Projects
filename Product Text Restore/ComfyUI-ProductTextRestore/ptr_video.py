"""Whole videos in and out for the Product Text Restore node.

The frames are held as 8-bit pictures: a clip of 1440 x 2560 with 243 frames takes 2.7 GB that way, 11 GB as ComfyUI's
float frames. The sound goes into the new file as it is (no second encoding), times and colour tags stay the source's.
"""
import os
from fractions import Fraction

import av
import numpy as np
from av.video.reformatter import Interpolation, VideoReformatter

COPY_AUDIO = ("aac", "mp3")          # fits into an MP4 unchanged
_FLAGS = [getattr(Interpolation, n, None) for n in ("BILINEAR", "ACCURATE_RND", "FULL_CHR_H_INT")]
# exact rounding both ways: without it a clip read and written once came out up to 1.7 of 255 darker or brighter
EXACT = {"interpolation": _FLAGS[0] | _FLAGS[1] | _FLAGS[2]} if None not in _FLAGS else {}


class Clip:
    """frames: uint8, N x H x W x 3 (RGB). times: the source's pts, or None = evenly spaced."""

    def __init__(self, frames, rate, times=None, time_base=None, tags=None, path=None, audio=None):
        self.frames, self.rate, self.times, self.time_base = frames, rate, times, time_base
        self.tags, self.path, self.audio = tags, path, audio

    def seconds(self, t):
        if self.times is None:
            return t / float(self.rate)
        t = min(t, len(self.times) - 1)
        return float((self.times[t] - self.times[0]) * self.time_base)


def plain_file(video):
    """The path of a VIDEO that is used as it is on disk; None for a trimmed, cropped or generated one."""
    try:
        path = video.get_stream_source()
        if not isinstance(path, (str, os.PathLike)) or not os.path.isfile(path):
            return None
        window = getattr(video, "get_active_trim_window", None)
        if window is not None and any(float(v) for v in window()):
            return None
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            if tuple(video.get_dimensions()) not in ((s.width, s.height), (s.height, s.width)):
                return None
        return str(path)
    except Exception:  # noqa: BLE001 - whatever this VIDEO is: its decoded frames always work
        return None


def _turned(frame, scaler):
    """An upright picture (phones store turned ones)."""
    a = scaler.reformat(frame, format="rgb24", **EXACT).to_ndarray()
    k = int(round(getattr(frame, "rotation", 0) / 90)) % 4
    return np.rot90(a, k) if k else a


def frames_of(path, tick=None):
    """The decoded frames of a file one by one: (picture, frame)."""
    with av.open(path) as c:
        s, scaler = c.streams.video[0], VideoReformatter()
        s.thread_type = "AUTO"
        for i, f in enumerate(c.decode(s)):
            if tick is not None:
                tick(i, s.frames)
            yield _turned(f, scaler), f


def read(video, tick=None):
    """A ComfyUI VIDEO as a Clip."""
    path = plain_file(video)
    if path is None:                                # trimmed, cropped or made in this workflow
        c = video.get_components()
        img = c.images
        n, h, w = img.shape[0], img.shape[1] // 2 * 2, img.shape[2] // 2 * 2
        frames = np.empty((n, h, w, 3), np.uint8)
        for t in range(n):
            frames[t] = np.clip(img[t, :h, :w, :3].cpu().float().numpy() * 255.0 + 0.5, 0, 255)
        return Clip(frames, Fraction(c.frame_rate).limit_denominator(100000), audio=c.audio)
    with av.open(path) as c:
        s = c.streams.video[0]
        rate, base, room = s.average_rate or Fraction(24), s.time_base, max(1, s.frames or 0)
    frames, times, tags, n = None, [], None, 0
    for a, f in frames_of(path, tick):
        if frames is None:
            h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2         # H.264 needs even sides
            frames = np.empty((room, h, w, 3), np.uint8)
            tags = tuple(int(getattr(f, k, d) or 0) for k, d in (("color_primaries", 2), ("color_trc", 2),
                                                                ("colorspace", 2), ("color_range", 0)))
        if n >= len(frames):
            frames = np.concatenate([frames, np.empty((max(16, n // 4), h, w, 3), np.uint8)])
        frames[n] = a[:h, :w]
        times.append(f.pts)
        n += 1
    if frames is None:
        raise RuntimeError("The video has no frames.")
    if None in times or any(b <= a for a, b in zip(times, times[1:])):
        times = None
    return Clip(frames[:n], rate, times, base, tags, path)


def _to_yuv(stream, tags):
    """Turns RGB frames into the stream's format with the same matrix the source was read with, so the colours come out
    the same in every player: untagged video is read as BT.601 and written back that way, untagged again."""
    ctx, scaler = stream.codec_context, VideoReformatter()
    prim, trc, matrix, _ = tags or (1, 13, 1, 1)    # frames made in the workflow: sRGB values as BT.709, like SaveVideo
    if matrix in (0, 3):
        matrix = 2
    ctx.color_primaries, ctx.color_trc, ctx.colorspace, ctx.color_range = prim or 2, trc or 2, matrix, 1
    size, fmt = (ctx.width, ctx.height), ctx.pix_fmt

    def turn(picture):
        f = av.VideoFrame.from_ndarray(np.ascontiguousarray(picture), format="rgb24")
        f = scaler.reformat(f, *size, fmt, dst_colorspace=5 if matrix == 2 else matrix, dst_color_range=1, **EXACT)
        f.colorspace, f.color_range = matrix, 1
        return f
    return turn


def _new_audio(out, audio):
    """A stream for ComfyUI's AUDIO, and its samples as frames."""
    wave = np.ascontiguousarray(audio["waveform"][0].cpu().float().numpy())
    if wave.shape[1] == 0:
        return None, []
    rate, mono = int(audio["sample_rate"]), wave.shape[0] == 1
    wave = wave[:2]
    s = out.add_stream("aac", rate=rate, layout="mono" if mono else "stereo")
    frames = []
    for i in range(0, wave.shape[1], 1024):
        f = av.AudioFrame.from_ndarray(np.ascontiguousarray(wave[:, i:i + 1024]), format="fltp",
                                       layout="mono" if mono else "stereo")
        f.sample_rate, f.pts, f.time_base = rate, i, Fraction(1, rate)
        frames.append(f)
    return s, frames


def write(path, clip, crf=12, tick=None):
    """The clip as H.264 in an MP4, with its sound: the source's packets unchanged where an MP4 can hold them."""
    n, h, w = clip.frames.shape[:3]
    out = av.open(path, "w", options={"movflags": "+faststart"})
    src = av.open(clip.path) if clip.path else None
    try:
        vs = out.add_stream("libx264", rate=clip.rate)
        vs.width, vs.height, vs.pix_fmt = w, h, "yuv420p"
        vs.options = {"crf": str(crf), "preset": "medium"}
        base = clip.time_base if clip.times else None
        if base:
            vs.codec_context.time_base = base
        turn = _to_yuv(vs, clip.tags)
        end = clip.seconds(n - 1) + 1.0 / float(clip.rate)
        a_in = src.streams.audio[0] if src is not None and src.streams.audio else None
        sound, a_out = iter(()), None
        if a_in is not None and a_in.codec_context.name in COPY_AUDIO:
            a_out = out.add_stream_from_template(a_in)
            sound = (p for p in src.demux(a_in) if p.dts is not None)
        elif a_in is not None:
            a_out = out.add_stream("aac", rate=a_in.codec_context.sample_rate)
            sound = src.decode(a_in)
        elif clip.audio is not None:
            a_out, frames = _new_audio(out, clip.audio)
            sound = iter(frames)
        start = float(clip.times[0] * base) if base else 0.0

        def play(until):
            """The sound up to a time, so picture and sound lie next to each other in the file."""
            nonlocal waiting
            while True:
                x = waiting if waiting is not None else next(sound, None)
                waiting = None
                if x is None:
                    return
                at = float(x.pts * x.time_base) if x.pts is not None else 0.0
                if at >= start + end:                # nothing after the last picture
                    continue
                if at > until:
                    waiting = x
                    return
                if isinstance(x, av.AudioFrame):
                    for p in a_out.encode(x):
                        out.mux(p)
                else:
                    x.stream = a_out
                    out.mux(x)
        waiting = None
        for t in range(n):
            f = turn(clip.frames[t])
            f.pts, f.time_base = (clip.times[t], base) if base else (t, 1 / Fraction(clip.rate))
            for p in vs.encode(f):
                out.mux(p)
            play(start + clip.seconds(t))
            if tick is not None:
                tick(t, n)
        for p in vs.encode():
            out.mux(p)
        play(float("inf"))
        if a_out is not None and not (a_in is not None and a_in.codec_context.name in COPY_AUDIO):
            for p in a_out.encode():
                out.mux(p)
    finally:
        out.close()
        if src is not None:
            src.close()
