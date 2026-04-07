from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from src.common.config import load_config
from src.common.io import write_json


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _load_sampled_frames_from_dir(frames_dir: Path) -> List[Dict[str, Any]]:
    pattern = re.compile(r"_(\d+\.\d+)\.jpg$", re.IGNORECASE)
    rows: List[Dict[str, Any]] = []
    for image_path in sorted(frames_dir.glob("frame_*.jpg")):
        match = pattern.search(image_path.name)
        if not match:
            continue
        ts = float(match.group(1))
        rows.append({"timestamp": ts, "path": str(image_path)})
    return rows


def _normalize_need_item(item: Dict[str, Any], idx: int, d2_cfg: Dict[str, Any]) -> Dict[str, Any]:
    window = item.get("time_window", {}) if isinstance(item.get("time_window"), dict) else {}
    before_default = float(d2_cfg.get("default_window_before_sec", 4.0))
    after_default = float(d2_cfg.get("default_window_after_sec", 4.0))

    before_sec = float(window.get("before_sec", before_default))
    after_sec = float(window.get("after_sec", after_default))

    try:
        anchor_timestamp = float(item.get("anchor_timestamp", 0.0))
    except (TypeError, ValueError):
        anchor_timestamp = 0.0

    return {
        "need_id": str(item.get("need_id", f"N{idx + 1:02d}")),
        "trigger_type": str(item.get("trigger_type", "")).strip(),
        "missing_info": str(item.get("missing_info", "")).strip(),
        "reason": str(item.get("reason", "")).strip(),
        "anchor_timestamp": max(anchor_timestamp, 0.0),
        "time_window": {"before_sec": max(before_sec, 0.0), "after_sec": max(after_sec, 0.0)},
        "expected_visual_evidence": str(item.get("expected_visual_evidence", "")).strip(),
        "low_confidence": bool(item.get("low_confidence", False)),
    }


def _format_transcript_for_prompt(segments: List[Dict[str, Any]], max_chars: int) -> str:
    blocks: List[str] = []
    total = 0
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start_time = float(seg.get("start_time", 0.0))
        end_time = float(seg.get("end_time", start_time))
        segment_id = int(seg.get("segment_id", 0))
        block = f"[seg={segment_id}][{start_time:.3f}-{end_time:.3f}] {text}"
        if total + len(block) + 1 > max_chars:
            break
        blocks.append(block)
        total += len(block) + 1
    return "\n".join(blocks)


def _extract_json_block(text: str) -> str:
    def _clean_response(raw_text: str) -> str:
        cleaned = raw_text.strip()
        # Drop reasoning blocks produced by thinking-style models.
        cleaned = re.sub(r"(?is)<think>[\s\S]*?</think>", "", cleaned).strip()
        # Prefer fenced JSON block when available.
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
        if fence_match:
            cleaned = fence_match.group(1).strip()
        return cleaned

    def _find_balanced_json_object(raw_text: str) -> str:
        start = -1
        depth = 0
        in_string = False
        escaped = False
        for idx, ch in enumerate(raw_text):
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
                continue
            if ch == "{":
                if depth == 0:
                    start = idx
                depth += 1
                continue
            if ch == "}":
                if depth == 0:
                    continue
                depth -= 1
                if depth == 0 and start != -1:
                    return raw_text[start : idx + 1]
        raise ValueError("Cannot find JSON object in model response.")

    cleaned_text = _clean_response(text)
    if cleaned_text.startswith("{") and cleaned_text.endswith("}"):
        return cleaned_text
    return _find_balanced_json_object(cleaned_text)


def _chat_completion(
    provider_cfg: Dict[str, Any],
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float,
    max_tokens: int,
    response_json: bool = False,
    timeout_sec: int = 120,
) -> str:
    api_key = str(provider_cfg.get("api_key", "")).strip()
    if not api_key:
        raise RuntimeError("Missing LLM api key. Please set llm.<provider>.api_key or llm.<provider>.api_key_env.")

    base_url = str(provider_cfg.get("base_url", "")).rstrip("/")
    if not base_url:
        raise RuntimeError("Missing LLM base_url. Please set llm.<provider>.base_url.")
    endpoint = f"{base_url}/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_json:
        payload["response_format"] = {"type": "json_object"}

    req = urllib.request.Request(
        url=endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"LLM request failed: status={e.code}, body={err_body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"LLM network error: {e}") from e

    data = json.loads(body)
    choices = data.get("choices", [])
    if not choices:
        raise RuntimeError(f"LLM response has no choices: {body}")

    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, list):
        text_parts = [str(part.get("text", "")) for part in content if isinstance(part, dict)]
        return "".join(text_parts)
    return str(content)


def _fallback_needs_from_transcript(
    segments: List[Dict[str, Any]], d1_cfg: Dict[str, Any], d2_cfg: Dict[str, Any]
) -> List[Dict[str, Any]]:
    hints = ("这个", "如下", "这里", "看", "动作", "步骤", "姿势", "器械", "按钮", "页面", "图")
    candidates: List[Dict[str, Any]] = []
    for seg in segments:
        text = str(seg.get("text", ""))
        if any(token in text for token in hints):
            start = float(seg.get("start_time", 0.0))
            candidates.append(
                {
                    "need_id": f"N{len(candidates) + 1:02d}",
                    "trigger_type": "其他视觉补充",
                    "missing_info": "该时刻画面中展示了什么具体对象/操作",
                    "reason": f"语音出现指代性表达：{text[:36]}",
                    "anchor_timestamp": start,
                    "time_window": {
                        "before_sec": float(d2_cfg.get("default_window_before_sec", 4.0)),
                        "after_sec": float(d2_cfg.get("default_window_after_sec", 4.0)),
                    },
                    "expected_visual_evidence": "器械外观、姿势、屏幕区域或操作顺序",
                    "low_confidence": True,
                }
            )

    fallback_need_count = int(d1_cfg.get("fallback_need_count", 6))
    return candidates[: max(fallback_need_count, 1)]


def _run_d1_needs_mining(
    transcript_rows: List[Dict[str, Any]], provider_cfg: Dict[str, Any], model_name: str, d1_cfg: Dict[str, Any], d2_cfg: Dict[str, Any]
) -> Dict[str, Any]:
    transcript_text = _format_transcript_for_prompt(
        transcript_rows, max_chars=int(d1_cfg.get("transcript_max_chars", 18000))
    )

    d1_prompt_cfg = d1_cfg.get("prompt", {}) if isinstance(d1_cfg.get("prompt"), dict) else {}
    default_system_prompt = (
        "你是视频教程理解辅助专家。你的任务是只根据带时间戳的录音转写，"
        "识别哪些信息必须从视频画面补充才能完整理解教程，并优先覆盖指定触发场景。"
    )
    default_user_template = (
        "下面是 transcript.jsonl 展平后的句级内容，每行都包含 segment_id 与时间区间：\n"
        "{transcript_lines}\n\n"
        "请识别“必须依赖视觉模态补充”的信息需求，优先覆盖以下触发场景：\n"
        "1) 出现指示代词：如“这里/那里/这个/那个/如下/上面/下面”等；\n"
        "2) 提及明确普通动作：如“点击/拖动/旋转/按下/抬手/下蹲/推举”等，或提及专业动作名称：如“卧推/引体向上/深蹲/硬拉/划船”等；\n"
        "3) 提及明确方位或空间关系：如“左侧/右侧/前后/上下/靠近/重叠/对齐”等；\n"
        "4) 提及幅度或精度：如“大一点/小一点/约30度/对齐到刻度/精确到某位置”等；\n"
        "5) 其他需要视觉辅助理解的情况（例如仅靠语音无法判断对象、姿势、顺序、位置）。\n\n"
        "请输出 JSON 对象，格式必须是：\n"
        "{\n"
        '  "items": [\n'
        "    {\n"
        '      "need_id": "N01",\n'
        '      "trigger_type": "指示代词|明确动作|空间关系|幅度精度|其他视觉补充",\n'
        '      "missing_info": "缺失的画面信息",\n'
        '      "reason": "为什么仅靠语音无法完整理解",\n'
        '      "anchor_timestamp": 12.3,\n'
        '      "time_window": {"before_sec": 4.0, "after_sec": 4.0},\n'
        '      "expected_visual_evidence": "希望在画面里看到的证据",\n'
        '      "low_confidence": false\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "要求：\n"
        "1) anchor_timestamp 必须与 transcript 中时间一致或接近；\n"
        "2) 每项必须可被后续检索帧并验证；\n"
        "3) 优先覆盖上面 5 类触发场景，且不得遗漏明显命中项；\n"
        "4) 若同一句命中多类，选择最主要触发类型写入 trigger_type；\n"
        "5) 仅输出 JSON，不要输出任何额外说明文字。"
    )
    system_prompt = str(d1_prompt_cfg.get("system", default_system_prompt))
    user_template = str(d1_prompt_cfg.get("user_template", default_user_template))
    user_prompt = user_template.replace("{transcript_lines}", transcript_text)

    errors: List[str] = []
    llm_text = ""
    extracted_json = ""
    raw_items: List[Dict[str, Any]] = []
    try:
        llm_text = _chat_completion(
            provider_cfg=provider_cfg,
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=float(d1_cfg.get("temperature", 0.2)),
            max_tokens=int(d1_cfg.get("max_output_tokens", 1200)),
            response_json=True,
            timeout_sec=int(d1_cfg.get("request_timeout_sec", 120)),
        )
        extracted_json = _extract_json_block(llm_text)
        raw = json.loads(extracted_json)
        raw_items = raw.get("items", []) if isinstance(raw, dict) else []
        items = [
            _normalize_need_item(item, idx=i, d2_cfg=d2_cfg)
            for i, item in enumerate(raw_items)
            if isinstance(item, dict)
        ]
        if items:
            return {
                "items": items,
                "used_fallback": False,
                "errors": errors,
                "debug": {
                    "llm_text": llm_text,
                    "extracted_json": extracted_json,
                    "raw_items": raw_items,
                    "parse_ok": True,
                },
            }
        errors.append("D1 model returned empty items; fallback applied.")
    except Exception as e:  # noqa: BLE001
        errors.append(f"D1 model call failed: {e}")

    fallback_items = _fallback_needs_from_transcript(transcript_rows, d1_cfg=d1_cfg, d2_cfg=d2_cfg)
    return {
        "items": fallback_items,
        "used_fallback": True,
        "errors": errors,
        "debug": {
            "llm_text": llm_text,
            "extracted_json": extracted_json,
            "raw_items": raw_items,
            "parse_ok": False,
        },
    }


def _select_frames_for_need(
    need: Dict[str, Any],
    primary_frames: List[Dict[str, Any]],
    secondary_frames: List[Dict[str, Any]],
    d2_cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    anchor = float(need.get("anchor_timestamp", 0.0))
    window = need.get("time_window", {})
    before_sec = float(window.get("before_sec", d2_cfg.get("default_window_before_sec", 4.0)))
    after_sec = float(window.get("after_sec", d2_cfg.get("default_window_after_sec", 4.0)))
    window_start = max(0.0, anchor - before_sec)
    window_end = anchor + after_sec

    inside_window_primary = [
        frame
        for frame in primary_frames
        if window_start <= float(frame.get("timestamp", 0.0)) <= window_end
    ]
    inside_window_secondary = [
        frame
        for frame in secondary_frames
        if window_start <= float(frame.get("timestamp", 0.0)) <= window_end
    ]

    offsets_cfg = d2_cfg.get("uniform_offsets_sec", [-4.0, -2.0, 0.0, 2.0, 4.0])
    if not isinstance(offsets_cfg, list) or not offsets_cfg:
        offsets_cfg = [-4.0, -2.0, 0.0, 2.0, 4.0]

    target_ts_list: List[float] = []
    for offset in offsets_cfg:
        try:
            target_ts = anchor + float(offset)
        except (TypeError, ValueError):
            continue
        # Keep sampling points strictly inside [anchor-before, anchor+after].
        if window_start <= target_ts <= window_end:
            target_ts_list.append(target_ts)

    if not target_ts_list:
        target_ts_list = [anchor]

    selected_rows: List[Dict[str, Any]] = []
    used_paths: set[str] = set()

    def pick_nearest_unique(candidates: List[Dict[str, Any]], target_ts: float) -> Dict[str, Any] | None:
        ranked = sorted(candidates, key=lambda x: abs(float(x.get("timestamp", 0.0)) - target_ts))
        for frame in ranked:
            frame_path = str(frame.get("path", ""))
            if frame_path in used_paths:
                continue
            return frame
        return None

    for target_ts in target_ts_list:
        selected = pick_nearest_unique(inside_window_primary, target_ts)
        if selected is None:
            selected = pick_nearest_unique(inside_window_secondary, target_ts)
        if selected is None:
            continue
        frame_path = str(selected.get("path", ""))
        used_paths.add(frame_path)
        frame_ts = float(selected.get("timestamp", 0.0))
        selected_rows.append(
            {
                "frame_path": frame_path,
                "frame_ts": frame_ts,
                "distance_to_anchor": abs(frame_ts - anchor),
            }
        )

    return selected_rows


def _encode_image_as_data_url(image_path: Path) -> str:
    suffix = image_path.suffix.lower()
    mime = "image/jpeg"
    if suffix == ".png":
        mime = "image/png"
    with image_path.open("rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{image_b64}"


def _format_transcript_window_for_need(
    segments: List[Dict[str, Any]],
    anchor: float,
    before_sec: float,
    after_sec: float,
    max_chars: int,
) -> str:
    window_start = max(0.0, anchor - before_sec)
    window_end = anchor + after_sec
    blocks: List[str] = []
    total = 0
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start_time = float(seg.get("start_time", 0.0))
        end_time = float(seg.get("end_time", start_time))
        # Keep segment if it overlaps the target time range.
        if end_time < window_start or start_time > window_end:
            continue
        segment_id = int(seg.get("segment_id", 0))
        block = f"[seg={segment_id}][{start_time:.3f}-{end_time:.3f}] {text}"
        if total + len(block) + 1 > max_chars:
            break
        blocks.append(block)
        total += len(block) + 1
    return "\n".join(blocks)


def _run_d3_visual_describe(
    need: Dict[str, Any],
    frames: List[Dict[str, Any]],
    transcript_rows: List[Dict[str, Any]],
    provider_cfg: Dict[str, Any],
    model_name: str,
    d3_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    anchor = float(need.get("anchor_timestamp", 0.0))
    time_window = need.get("time_window", {})
    before_sec = float(time_window.get("before_sec", 4.0))
    after_sec = float(time_window.get("after_sec", 4.0))
    global_transcript = _format_transcript_for_prompt(
        transcript_rows, max_chars=int(d3_cfg.get("transcript_context_max_chars", 2500))
    )
    local_transcript = _format_transcript_window_for_need(
        transcript_rows,
        anchor=anchor,
        before_sec=float(d3_cfg.get("transcript_local_before_sec", max(before_sec * 2, 8.0))),
        after_sec=float(d3_cfg.get("transcript_local_after_sec", max(after_sec * 2, 8.0))),
        max_chars=int(d3_cfg.get("transcript_local_max_chars", 2200)),
    )

    prompt_text = (
        "你将收到某个视频教程时刻附近的若干帧，以及该视频的录音转写文本（audio transcript）。\n"
        "任务目标：\n"
        "1) 判断视频主题（这段教程整体在讲什么）；\n"
        "2) 提炼这段内容的理解要点；\n"
        "3) 重点描述人物动作细节（起始姿态、运动轨迹、关键关节/身体部位）；\n"
        "4) 重点描述画面中物体的位置与相对关系（左/右/前/后/上下/远近、人与器械关系）。\n"
        "要求：\n"
        "- 必须优先回答 missing_info；\n"
        "- 观察信息尽量详细，但不能臆测；\n"
        "- 若证据不足，请明确写出“不确定”；\n"
        "- 只能输出 JSON，不要输出额外说明文字。\n\n"
        f"need_id={need.get('need_id')}\n"
        f"anchor_timestamp={anchor:.3f}\n"
        f"time_window_before_after=({before_sec:.3f}, {after_sec:.3f})\n"
        f"missing_info={need.get('missing_info')}\n"
        f"expected_visual_evidence={need.get('expected_visual_evidence')}\n\n"
        "【录音转写-全局摘要（截断）】\n"
        f"{global_transcript if global_transcript else '（无可用转写）'}\n\n"
        "【录音转写-锚点附近片段】\n"
        f"{local_transcript if local_transcript else '（锚点附近无可用转写）'}\n\n"
        "请只输出 JSON：\n"
        "{\n"
        '  "video_theme": "视频主题",\n'
        '  "understanding_keypoints": ["要点1", "要点2"],\n'
        '  "action_details": "人物动作细节（尽量详细）",\n'
        '  "object_spatial_relations": "画面物体位置和相对关系（尽量详细）",\n'
        '  "visual_findings": "综合观察结论（需显式回应 missing_info）",\n'
        '  "confidence": 0.0\n'
        "}"
    )

    max_images_per_need = max(1, int(d3_cfg.get("max_images_per_need", 5)))
    content_parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    evidence_frames: List[str] = []
    for frame in frames[:max_images_per_need]:
        frame_path = Path(str(frame.get("frame_path", "")))
        if not frame_path.exists():
            continue
        content_parts.append(
            {"type": "image_url", "image_url": {"url": _encode_image_as_data_url(frame_path)}}
        )
        evidence_frames.append(str(frame_path))

    if not evidence_frames:
        return {
            "need_id": need.get("need_id"),
            "visual_findings": "未找到可用帧，无法生成视觉补充。",
            "evidence_frames": [],
            "confidence": 0.0,
            "error": "No available frames for this need.",
        }

    try:
        llm_text = _chat_completion(
            provider_cfg=provider_cfg,
            model=model_name,
            messages=[{"role": "user", "content": content_parts}],
            temperature=float(d3_cfg.get("temperature", 0.2)),
            max_tokens=int(d3_cfg.get("max_output_tokens", 700)),
            response_json=True,
            timeout_sec=int(d3_cfg.get("request_timeout_sec", 600)),
        )
        parsed = json.loads(_extract_json_block(llm_text))
        video_theme = str(parsed.get("video_theme", "")).strip()
        keypoints = parsed.get("understanding_keypoints", [])
        if isinstance(keypoints, list):
            keypoints = [str(item).strip() for item in keypoints if str(item).strip()]
        else:
            keypoints = []
        action_details = str(parsed.get("action_details", "")).strip()
        object_spatial_relations = str(parsed.get("object_spatial_relations", "")).strip()
        visual_findings = str(parsed.get("visual_findings", "")).strip()
        if not visual_findings:
            parts: List[str] = []
            if video_theme:
                parts.append(f"主题：{video_theme}")
            if keypoints:
                parts.append("要点：" + "；".join(keypoints))
            if action_details:
                parts.append(f"动作细节：{action_details}")
            if object_spatial_relations:
                parts.append(f"位置关系：{object_spatial_relations}")
            visual_findings = " ".join(parts).strip()
        return {
            "need_id": need.get("need_id"),
            "video_theme": video_theme,
            "understanding_keypoints": keypoints,
            "action_details": action_details,
            "object_spatial_relations": object_spatial_relations,
            "visual_findings": visual_findings,
            "evidence_frames": evidence_frames,
            "confidence": float(parsed.get("confidence", 0.0)),
            "error": "",
        }
    except Exception as e:  # noqa: BLE001
        return {
            "need_id": need.get("need_id"),
            "video_theme": "",
            "understanding_keypoints": [],
            "action_details": "",
            "object_spatial_relations": "",
            "visual_findings": "视觉模型调用失败，未生成可靠补充结论。",
            "evidence_frames": evidence_frames,
            "confidence": 0.0,
            "error": str(e),
        }


def run_module_d(video_id: str, config_path: str | Path = "configs/default.yaml") -> Dict[str, Any]:
    config = load_config(config_path)
    output_root = Path(config.get("output", {}).get("root_dir", "outputs")) / video_id
    module_d_cfg = config.get("module_d", {})
    input_cfg = module_d_cfg.get("input", {})
    output_cfg = module_d_cfg.get("output", {})
    d1_cfg = module_d_cfg.get("d1", {})
    d2_cfg = module_d_cfg.get("d2", {})
    d3_cfg = module_d_cfg.get("d3", {})
    llm_cfg = config.get("llm", {})
    if not isinstance(llm_cfg, dict):
        raise RuntimeError("Missing `llm` config.")
    active_provider = str(llm_cfg.get("active_provider", "aliyun")).strip() or "aliyun"
    provider_cfg = llm_cfg.get(active_provider)
    if not isinstance(provider_cfg, dict):
        provider_cfg = llm_cfg.get("aliyun")
        if isinstance(provider_cfg, dict):
            active_provider = "aliyun"
        else:
            raise RuntimeError(f"LLM provider config not found for active_provider={active_provider}.")
    models_cfg = provider_cfg.get("models", {})

    transcript_path = output_root / str(input_cfg.get("transcript_file", "transcript.jsonl"))
    keyframes_path = output_root / str(input_cfg.get("keyframes_file", "keyframes.json"))
    supplemental_path = output_root / str(output_cfg.get("supplemental_file", "supplemental_context.json"))
    d1_llm_raw_path = output_root / str(output_cfg.get("d1_llm_raw_file", "d1_llm_raw.json"))

    if not transcript_path.exists():
        raise FileNotFoundError(f"transcript not found: {transcript_path}")
    if not keyframes_path.exists():
        raise FileNotFoundError(f"keyframes not found: {keyframes_path}")

    transcript_rows = _read_jsonl(transcript_path)
    with keyframes_path.open("r", encoding="utf-8") as f:
        keyframes_payload = json.load(f)
    keyframe_frames = keyframes_payload.get("frames", [])
    if not isinstance(keyframe_frames, list):
        raise RuntimeError("keyframes.json invalid: `frames` must be a list.")
    sampled_frames = _load_sampled_frames_from_dir(output_root / "frames")
    prefer_keyframes = bool(d2_cfg.get("prefer_keyframes", True))
    if prefer_keyframes:
        primary_frames = keyframe_frames
        secondary_frames = sampled_frames
    else:
        primary_frames = sampled_frames
        secondary_frames = keyframe_frames

    print(f"[ModuleD] Start video_id={video_id}", flush=True)
    print("[ModuleD] Step 1/4: mining visual needs from timestamped transcript...", flush=True)
    d1_result = _run_d1_needs_mining(
        transcript_rows=transcript_rows,
        provider_cfg=provider_cfg,
        model_name=str(models_cfg.get("text", "gemini-3.1-pro-preview-all")),
        d1_cfg=d1_cfg,
        d2_cfg=d2_cfg,
    )
    d1_debug = d1_result.get("debug", {}) if isinstance(d1_result.get("debug"), dict) else {}
    write_json(
        d1_llm_raw_path,
        {
            "video_id": video_id,
            "provider": active_provider,
            "model": str(models_cfg.get("text", "gemini-3.1-pro-preview-all")),
            "used_fallback": bool(d1_result.get("used_fallback", False)),
            "errors": d1_result.get("errors", []),
            "llm_text": str(d1_debug.get("llm_text", "")),
            "extracted_json": str(d1_debug.get("extracted_json", "")),
            "raw_items": d1_debug.get("raw_items", []),
            "parse_ok": bool(d1_debug.get("parse_ok", False)),
        },
    )
    needs = d1_result.get("items", [])
    print(f"[ModuleD] Step 1/4 done: need_count={len(needs)}", flush=True)

    print("[ModuleD] Step 2/4: retrieving neighbor frames for each need...", flush=True)
    retrieved_items: List[Dict[str, Any]] = []
    for need in needs:
        selected_frames = _select_frames_for_need(
            need=need,
            primary_frames=primary_frames,
            secondary_frames=secondary_frames,
            d2_cfg=d2_cfg,
        )
        retrieved_items.append({**need, "retrieved_frames": selected_frames})
    print("[ModuleD] Step 2/4 done", flush=True)

    print("[ModuleD] Step 3/4: generating visual findings...", flush=True)
    d3_enabled = bool(d3_cfg.get("enabled", True))
    visual_items: List[Dict[str, Any]] = []
    total_items = len(retrieved_items)
    for idx, item in enumerate(retrieved_items, start=1):
        progress_pct = (idx / total_items * 100.0) if total_items else 100.0
        print(
            f"[ModuleD] Step 3/4 progress: {idx}/{total_items} ({progress_pct:.1f}%) "
            f"need_id={item.get('need_id', '')}",
            flush=True,
        )
        if d3_enabled:
            visual_result = _run_d3_visual_describe(
                need=item,
                frames=item.get("retrieved_frames", []),
                transcript_rows=transcript_rows,
                provider_cfg=provider_cfg,
                model_name=str(models_cfg.get("vision", models_cfg.get("text", "gemini-3.1-pro-preview-all"))),
                d3_cfg=d3_cfg,
            )
        else:
            visual_result = {
                "need_id": item.get("need_id"),
                "video_theme": "",
                "understanding_keypoints": [],
                "action_details": "",
                "object_spatial_relations": "",
                "visual_findings": "D3 disabled by config.",
                "evidence_frames": [f.get("frame_path") for f in item.get("retrieved_frames", [])],
                "confidence": 0.0,
                "error": "",
            }
        visual_items.append({**item, **visual_result})
    print("[ModuleD] Step 3/4 done", flush=True)

    print("[ModuleD] Step 4/4: writing supplemental context...", flush=True)
    payload = {
        "video_id": video_id,
        "source": {
            "transcript_path": str(transcript_path),
            "keyframes_path": str(keyframes_path),
        },
        "meta": {
            "d1_used_fallback": bool(d1_result.get("used_fallback", False)),
            "errors": d1_result.get("errors", []),
            "item_count": len(visual_items),
            "d1_llm_raw_path": str(d1_llm_raw_path),
        },
        "items": visual_items,
    }
    write_json(supplemental_path, payload)
    print(f"[ModuleD] Step 4/4 done: {supplemental_path}", flush=True)

    return {
        "video_id": video_id,
        "supplemental_path": str(supplemental_path),
        "d1_llm_raw_path": str(d1_llm_raw_path),
        "need_count": len(needs),
        "item_count": len(visual_items),
        "d1_used_fallback": bool(d1_result.get("used_fallback", False)),
    }
