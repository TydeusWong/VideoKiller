from __future__ import annotations

from pathlib import Path
import subprocess
from typing import List

import cv2

from src.common.models import FrameInfo


def sample_video_frames(video_path: str | Path, output_dir: str | Path, sample_fps: float) -> List[FrameInfo]:
    if sample_fps <= 0:
        raise ValueError("sample_fps must be greater than 0.")

    source = str(video_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        return _sample_video_frames_with_ffmpeg(video_path, output_dir, sample_fps)

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(int(round(video_fps / sample_fps)), 1)

    sampled_frames: List[FrameInfo] = []
    frame_idx = 0
    sampled_idx = 0
    success, frame = cap.read()
    while success:
        if frame_idx % frame_interval == 0:
            timestamp = frame_idx / video_fps
            frame_path = out_dir / f"frame_{sampled_idx:05d}_{timestamp:09.3f}.jpg"
            cv2.imwrite(str(frame_path), frame)
            sampled_frames.append(
                FrameInfo(index=sampled_idx, timestamp=timestamp, path=str(frame_path))
            )
            sampled_idx += 1
        frame_idx += 1
        success, frame = cap.read()

    cap.release()

    if sampled_frames:
        return sampled_frames
    return _sample_video_frames_with_ffmpeg(video_path, output_dir, sample_fps)


def _sample_video_frames_with_ffmpeg(
    video_path: str | Path, output_dir: str | Path, sample_fps: float
) -> List[FrameInfo]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_pattern = out_dir / "frame_%05d.jpg"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"fps={sample_fps}",
        str(frame_pattern),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Cannot open video: {video_path}. ffmpeg error: {result.stderr}")

    frame_paths = sorted(out_dir.glob("frame_*.jpg"))
    sampled_frames: List[FrameInfo] = []
    for idx, frame_path in enumerate(frame_paths):
        sampled_frames.append(
            FrameInfo(
                index=idx,
                timestamp=idx / sample_fps,
                path=str(frame_path),
            )
        )
    if not sampled_frames:
        raise RuntimeError(f"Cannot decode video frames from: {video_path}")
    return sampled_frames
