from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from src.common.config import load_config
from src.common.io import write_json, write_jsonl
from src.ingest.asr_funasr import transcribe_with_funasr
from src.ingest.audio import extract_audio_wav
from src.parse.frame_sampler import sample_video_frames
from src.parse.keyframe_selector import KeyframeConfig, select_keyframes


def _video_id_from_path(video_path: str | Path) -> str:
    return Path(video_path).stem


def run_module_a(video_path: str | Path, config_path: str | Path = "configs/default.yaml") -> Dict[str, Any]:
    config = load_config(config_path)
    video_id = _video_id_from_path(video_path)
    print(f"[ModuleA] Start parsing video_id={video_id}", flush=True)

    output_root = Path(config.get("output", {}).get("root_dir", "outputs")) / video_id
    frames_dir = output_root / "frames"
    transcript_path = output_root / "transcript.jsonl"
    keyframes_path = output_root / "keyframes.json"
    audio_path = output_root / "audio.wav"

    pipeline_cfg = config.get("pipeline", {})
    ingest_audio_cfg = config.get("ingest", {}).get("audio", {})

    print("[ModuleA] Step 1/4: sampling frames...", flush=True)
    frame_infos = sample_video_frames(
        video_path=video_path,
        output_dir=frames_dir,
        sample_fps=float(pipeline_cfg.get("frame_sample_fps", 1.0)),
    )
    print(f"[ModuleA] Step 1/4 done: sampled_frame_count={len(frame_infos)}", flush=True)

    keyframe_cfg = KeyframeConfig(
        clip_model_name=str(pipeline_cfg.get("clip_model_name", "openai/clip-vit-base-patch32")),
        dino_model_name=str(pipeline_cfg.get("dino_model_name", "facebook/dinov2-base")),
        clip_similarity_threshold=float(pipeline_cfg.get("clip_similarity_threshold", 0.96)),
        dino_similarity_threshold=float(pipeline_cfg.get("dino_similarity_threshold", 0.97)),
        fusion_strategy=str(pipeline_cfg.get("keyframe_fusion_strategy", "intersection")),
        device=str(pipeline_cfg.get("device", "cpu")),
    )
    print("[ModuleA] Step 2/4: selecting keyframes (CLIP + DINO)...", flush=True)
    keyframe_result = select_keyframes(frame_infos, keyframe_cfg)

    selected_frames = [frame_infos[i] for i in keyframe_result.selected_indices]
    keyframe_payload = {
        "video_id": video_id,
        "strategy": keyframe_result.strategy,
        "clip_indices": keyframe_result.clip_indices,
        "dino_indices": keyframe_result.dino_indices,
        "selected_indices": keyframe_result.selected_indices,
        "frames": [f.model_dump() for f in selected_frames],
    }
    write_json(keyframes_path, keyframe_payload)
    print(f"[ModuleA] Step 2/4 done: keyframe_count={len(selected_frames)}", flush=True)

    print("[ModuleA] Step 3/4: extracting wav audio...", flush=True)
    extract_audio_wav(
        video_path=video_path,
        audio_path=audio_path,
        sample_rate=int(ingest_audio_cfg.get("sample_rate", 16000)),
        channels=int(ingest_audio_cfg.get("channels", 1)),
        codec=str(ingest_audio_cfg.get("codec", "pcm_s16le")),
    )
    print("[ModuleA] Step 3/4 done", flush=True)
    print("[ModuleA] Step 4/4: transcribing with FunASR...", flush=True)
    transcript_segments = transcribe_with_funasr(
        audio_path=audio_path,
        model_name=str(pipeline_cfg.get("funasr_model", "paraformer-zh")),
        vad_model=str(pipeline_cfg.get("funasr_vad_model", "fsmn-vad")),
        punc_model=str(pipeline_cfg.get("funasr_punc_model", "ct-punc")),
        spk_model=str(pipeline_cfg.get("funasr_spk_model", "cam++")),
    )
    write_jsonl(transcript_path, [segment.model_dump() for segment in transcript_segments])
    print(f"[ModuleA] Step 4/4 done: transcript_segment_count={len(transcript_segments)}", flush=True)

    return {
        "video_id": video_id,
        "frames_dir": str(frames_dir),
        "keyframes_path": str(keyframes_path),
        "transcript_path": str(transcript_path),
        "sampled_frame_count": len(frame_infos),
        "keyframe_count": len(selected_frames),
        "transcript_segment_count": len(transcript_segments),
    }
