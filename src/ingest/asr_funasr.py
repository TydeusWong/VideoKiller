from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from funasr import AutoModel

from src.common.models import TranscriptSegment


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def transcribe_with_funasr(
    audio_path: str | Path,
    model_name: str = "paraformer-zh",
    vad_model: str = "fsmn-vad",
    punc_model: str = "ct-punc",
    spk_model: str = "cam++",
) -> List[TranscriptSegment]:
    model = AutoModel(
        model=model_name,
        vad_model=vad_model,
        punc_model=punc_model,
        spk_model=spk_model,
    )

    # FunASR 返回格式因版本可能略有差异，这里尽量兼容常见结构。
    result = model.generate(input=str(audio_path), sentence_timestamp=True)
    normalized: List[Dict[str, Any]] = result if isinstance(result, list) else [result]

    segments: List[TranscriptSegment] = []
    segment_id = 0
    for item in normalized:
        sentence_info = item.get("sentence_info", [])
        if sentence_info:
            for sent in sentence_info:
                start_ms = sent.get("start", 0)
                end_ms = sent.get("end", start_ms)
                text = sent.get("text", "").strip()
                if not text:
                    continue
                segments.append(
                    TranscriptSegment(
                        segment_id=segment_id,
                        start_time=_safe_float(start_ms, 0.0) / 1000.0,
                        end_time=_safe_float(end_ms, 0.0) / 1000.0,
                        text=text,
                    )
                )
                segment_id += 1
            continue

        # 兜底：没有 sentence_info 时使用整段文本。
        text = str(item.get("text", "")).strip()
        if text:
            segments.append(
                TranscriptSegment(
                    segment_id=segment_id,
                    start_time=0.0,
                    end_time=0.0,
                    text=text,
                )
            )
            segment_id += 1

    return segments
