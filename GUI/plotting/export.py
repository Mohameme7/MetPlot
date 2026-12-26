"""Video (MP4) and GIF export session manager."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

@dataclass
class _ExportSession:
    session_id: str
    temp_dir: str
    output_path: str
    fmt: str  # "mp4" or "gif"
    fps: int
    frames: list[str] = field(default_factory=list)


class ExportSessionManager:
    """Collects composited WebGL+OSM PNG frames and encodes them into MP4 or GIF."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, _ExportSession] = {}

    def start(self, output_path: str, fmt: str = "mp4", fps: int = 6) -> str:
        sid = uuid.uuid4().hex
        temp_dir = tempfile.mkdtemp(prefix=f"metplot_exp_{sid[:8]}_")
        fmt_clean = "gif" if fmt.lower() == "gif" else "mp4"
        with self._lock:
            self._sessions[sid] = _ExportSession(
                session_id=sid,
                temp_dir=temp_dir,
                output_path=output_path,
                fmt=fmt_clean,
                fps=max(1, min(60, int(fps))),
            )
        return sid

    def add_frame(self, sid: str, index: int, frame_bytes: bytes) -> int:
        with self._lock:
            sess = self._sessions.get(sid)
            if not sess:
                raise KeyError("Export session not found")
            ext = ".jpg" if frame_bytes[:2] == b"\xff\xd8" else ".png"
            frame_path = os.path.join(sess.temp_dir, f"frame_{index:05d}{ext}")
            with open(frame_path, "wb") as f:
                f.write(frame_bytes)
            sess.frames.append(frame_path)
            return len(sess.frames)

    def finish(self, sid: str) -> str:
        with self._lock:
            sess = self._sessions.pop(sid, None)
        if not sess:
            raise KeyError("Export session not found")

        try:
            frames = sorted(sess.frames)
            if not frames:
                raise ValueError("No frames were captured for export.")

            out_path = sess.output_path
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

            if sess.fmt == "gif":
                self._encode_gif(frames, out_path, sess.fps)
            else:
                self._encode_mp4(frames, out_path, sess.fps)
            return out_path
        finally:
            shutil.rmtree(sess.temp_dir, ignore_errors=True)

    def abort(self, sid: str) -> None:
        with self._lock:
            sess = self._sessions.pop(sid, None)
        if sess:
            shutil.rmtree(sess.temp_dir, ignore_errors=True)

    @staticmethod
    def _find_ffmpeg() -> str | None:
        """Locate ffmpeg: PATH first, then the imageio-ffmpeg bundled binary (pip install imageio-ffmpeg)."""
        found = shutil.which("ffmpeg")
        if found:
            return found
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
            if exe and os.path.exists(exe):
                return exe
        except Exception:
            pass
        return None

    @staticmethod
    def _encode_gif(frame_paths: list[str], out_path: str, fps: int) -> None:
        fps = max(1, int(fps))
        ffmpeg_bin = ExportSessionManager._find_ffmpeg()
        if ffmpeg_bin:
            # Single global optimal palette + error-diffusion dithering => no per-frame flicker / banding.
            ext = os.path.splitext(frame_paths[0])[1] or ".png"
            pattern = os.path.join(os.path.dirname(frame_paths[0]), f"frame_%05d{ext}")
            vf = (
                "split[s0][s1];"
                "[s0]palettegen=max_colors=256:stats_mode=full[p];"
                "[s1][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle"
            )
            cmd = [
                ffmpeg_bin, "-y",
                "-framerate", str(fps),
                "-i", pattern,
                "-vf", vf,
                "-loop", "0",
                out_path,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and os.path.exists(out_path):
                return
            logger.warning("ffmpeg GIF encode failed (%s), falling back to Pillow", res.stderr[-400:])

        # Pillow fallback: ONE shared palette built from sampled frames (prevents palette flicker).
        n = len(frame_paths)
        sample_ids = sorted({int(round(i)) for i in np.linspace(0, n - 1, min(n, 10))})
        samples = [Image.open(frame_paths[i]).convert("RGB") for i in sample_ids]
        sw = min(samples[0].width, 640)
        sh = max(1, int(samples[0].height * sw / samples[0].width))
        small = [s.resize((sw, sh), Image.Resampling.LANCZOS) for s in samples]
        montage = Image.new("RGB", (sw, sh * len(small)))
        for k, s in enumerate(small):
            montage.paste(s, (0, k * sh))
        palette_img = montage.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)

        images = []
        for fp in frame_paths:
            rgb = Image.open(fp).convert("RGB")
            images.append(rgb.quantize(palette=palette_img, dither=Image.Dither.FLOYDSTEINBERG))
        duration_ms = max(20, int(round(1000.0 / fps)))
        images[0].save(
            out_path,
            save_all=True,
            append_images=images[1:],
            duration=duration_ms,
            loop=0,
            optimize=False,
            disposal=1,
        )

    @staticmethod
    def _encode_mp4(frame_paths: list[str], out_path: str, fps: int) -> None:
        ffmpeg_bin = ExportSessionManager._find_ffmpeg()
        if ffmpeg_bin:
            # Lossless PNG frames -> high-quality H.264 (bt709 colour, even dimensions, web-friendly faststart).
            ext = os.path.splitext(frame_paths[0])[1] or ".png"
            pattern = os.path.join(os.path.dirname(frame_paths[0]), f"frame_%05d{ext}")
            vf = (
                "pad=ceil(iw/2)*2:ceil(ih/2)*2,"
                "scale=out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int+lanczos,"
                "format=yuv420p"
            )
            cmd = [
                ffmpeg_bin, "-y",
                "-framerate", str(fps),
                "-i", pattern,
                "-vf", vf,
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "16",
                "-pix_fmt", "yuv420p",
                "-colorspace", "bt709",
                "-color_primaries", "bt709",
                "-color_trc", "bt709",
                "-movflags", "+faststart",
                out_path,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and os.path.exists(out_path):
                return
            logger.warning("ffmpeg failed (%s), falling back to OpenCV", res.stderr[-400:])

        # Fallback to OpenCV VideoWriter (prefers H.264 codecs when the build provides them)
        import cv2

        first = cv2.imread(frame_paths[0])
        h, w = first.shape[:2]
        w -= w % 2
        h -= h % 2
        writer = None
        for tag in ("avc1", "H264", "mp4v"):
            wr = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*tag), float(fps), (w, h))
            if wr.isOpened():
                writer = wr
                break
            wr.release()
        if writer is None:
            raise RuntimeError("No usable MP4 encoder found. Install ffmpeg or `pip install imageio-ffmpeg`.")
        try:
            for fp in frame_paths:
                img = cv2.imread(fp)
                if img.shape[:2] != (h, w):
                    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                writer.write(img)
        finally:
            writer.release()
