from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from src.common.config import load_config
from src.common.io import write_json


def _extract_json_object(text: str) -> str:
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
        raise ValueError("Cannot locate JSON object in model response.")

    cleaned_text = _clean_response(text)
    if cleaned_text.startswith("{") and cleaned_text.endswith("}"):
        return cleaned_text
    return _find_balanced_json_object(cleaned_text)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _format_transcript_lines(segments: List[Dict[str, Any]], max_chars: int) -> str:
    lines: List[str] = []
    total = 0
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        sid = int(seg.get("segment_id", 0))
        st = _safe_float(seg.get("start_time"), 0.0)
        et = _safe_float(seg.get("end_time"), st)
        line = f"[seg={sid}][{st:.3f}-{et:.3f}] {text}"
        if total + len(line) + 1 > max_chars:
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)


def _truncate_json_for_prompt(payload: Dict[str, Any], max_chars: int) -> str:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...TRUNCATED..."


def _chat_completion(
    provider_cfg: Dict[str, Any],
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    api_key = str(provider_cfg.get("api_key", "")).strip()
    if not api_key:
        raise RuntimeError("Missing LLM api key. Please set llm.<provider>.api_key or llm.<provider>.api_key_env.")

    base_url = str(provider_cfg.get("base_url", "")).rstrip("/")
    if not base_url:
        raise RuntimeError("Missing LLM base_url. Please set llm.<provider>.base_url.")
    endpoint = f"{base_url}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }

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
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Aliyun model request failed: status={e.code}, body={err_body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Aliyun model network error: {e}") from e

    parsed = json.loads(body)
    choices = parsed.get("choices", [])
    if not choices:
        raise RuntimeError(f"Empty model choices: {body}")
    return str(choices[0].get("message", {}).get("content", "")).strip()


def _repair_json_with_llm(provider_cfg: Dict[str, Any], model: str, broken_json: str) -> str:
    system_prompt = "你是 JSON 修复助手。你只能输出合法 JSON 对象，不得输出其他文本。"
    user_prompt = (
        "请修复下面这段 JSON 文本中的语法错误，保持语义不变，"
        "并仅输出修复后的 JSON 对象：\n\n"
        f"{broken_json}"
    )
    return _chat_completion(
        provider_cfg=provider_cfg,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
        max_tokens=2600,
    )


def _resolve_llm_provider_config(config: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
    llm_cfg = config.get("llm", {})
    if not isinstance(llm_cfg, dict):
        raise RuntimeError("Missing `llm` config.")

    active_provider = str(llm_cfg.get("active_provider", "aliyun")).strip() or "aliyun"
    provider_cfg = llm_cfg.get(active_provider)
    if isinstance(provider_cfg, dict):
        return active_provider, provider_cfg

    fallback_cfg = llm_cfg.get("aliyun")
    if isinstance(fallback_cfg, dict):
        return "aliyun", fallback_cfg
    raise RuntimeError(f"LLM provider config not found for active_provider={active_provider}.")


def _normalize_workflow(
    video_id: str,
    branch: str,
    transcript_rows: List[Dict[str, Any]],
    raw: Dict[str, Any],
) -> Dict[str, Any]:
    start_time = min((_safe_float(s.get("start_time"), 0.0) for s in transcript_rows), default=0.0)
    end_time = max((_safe_float(s.get("end_time"), 0.0) for s in transcript_rows), default=0.0)

    steps_raw = raw.get("steps", [])
    steps: List[Dict[str, Any]] = []
    for i, st in enumerate(steps_raw):
        if not isinstance(st, dict):
            continue
        sid = str(st.get("id") or f"st_{i + 1:03d}")
        stime = max(_safe_float(st.get("start_time"), start_time), 0.0)
        etime = max(_safe_float(st.get("end_time"), stime), stime)
        concise = str(st.get("concise", "")).strip()
        verbose = str(st.get("verbose", "")).strip()
        if not concise or not verbose:
            continue
        steps.append(
            {
                "id": sid,
                "title": str(st.get("title", f"步骤 {i + 1}")).strip() or f"步骤 {i + 1}",
                "start_time": stime,
                "end_time": etime,
                "concise": concise,
                "verbose": verbose,
                "description": verbose,
                "warnings": [str(w).strip() for w in st.get("warnings", []) if str(w).strip()],
            }
        )

    chapters_raw = raw.get("chapters", [])
    chapters: List[Dict[str, Any]] = []
    for i, ch in enumerate(chapters_raw):
        if not isinstance(ch, dict):
            continue
        cid = str(ch.get("id") or f"ch_{i + 1:02d}")
        cstart = max(_safe_float(ch.get("start_time"), start_time), 0.0)
        cend = max(_safe_float(ch.get("end_time"), cstart), cstart)
        chapters.append(
            {
                "id": cid,
                "title": str(ch.get("title", f"章节 {i + 1}")).strip() or f"章节 {i + 1}",
                "summary": str(ch.get("summary", f"本章目标：完成章节 {i + 1} 的核心内容。")).strip(),
                "start_time": cstart,
                "end_time": cend,
                "step_ids": [str(x) for x in ch.get("step_ids", [])],
            }
        )

    if not steps:
        raise ValueError("No valid steps produced.")
    if not chapters:
        chapters = [
            {
                "id": "ch_01",
                "title": "章节 1",
                "summary": "本章目标：完成本教程核心流程。",
                "start_time": start_time,
                "end_time": end_time,
                "step_ids": [step["id"] for step in steps],
            }
        ]

    return {
        "video_id": video_id,
        "branch": branch,
        "input_source": f"transcript + {('hierarchy' if branch.upper() == 'B' else 'supplemental_context')}",
        "start_time": start_time,
        "end_time": end_time,
        "chapters": chapters,
        "steps": steps,
        "warnings": [str(w).strip() for w in raw.get("warnings", []) if str(w).strip()],
    }


def _build_fallback_workflow(
    video_id: str,
    branch: str,
    transcript_rows: List[Dict[str, Any]],
    context_payload: Dict[str, Any],
) -> Dict[str, Any]:
    def _is_placeholder_concise(text: str) -> bool:
        normalized = text.strip()
        placeholders = {
            "该时刻画面中展示了什么具体对象/操作",
            "根据画面完成该步骤",
        }
        return not normalized or normalized in placeholders

    def _strip_reason_prefix(text: str) -> str:
        stripped = text.strip()
        for prefix in ("语音出现指代性表达：", "语音出现指代性表达:", "语音：", "语音:"):
            if stripped.startswith(prefix):
                return stripped[len(prefix) :].strip()
        return stripped

    def _clip_sentence(text: str, limit: int = 36) -> str:
        text = " ".join(text.split())
        if len(text) <= limit:
            return text
        return text[:limit].rstrip("，,。.;；:： ") + "..."

    steps: List[Dict[str, Any]] = []
    concise_counter: Dict[str, int] = {}
    if branch.upper() == "D":
        for i, item in enumerate(context_payload.get("items", [])):
            if not isinstance(item, dict):
                continue
            anchor = _safe_float(item.get("anchor_timestamp"), 0.0)
            missing_info = str(item.get("missing_info", "")).strip()
            reason = _strip_reason_prefix(str(item.get("reason", "")).strip())
            visual_findings = str(item.get("visual_findings", "")).strip()

            concise_source = missing_info
            if _is_placeholder_concise(concise_source):
                concise_source = reason or visual_findings or "根据画面完成该步骤"
            concise = _clip_sentence(concise_source)

            concise_counter[concise] = concise_counter.get(concise, 0) + 1
            if concise_counter[concise] > 1:
                concise = f"{concise}（{concise_counter[concise]}）"

            steps.append(
                {
                    "id": f"st_{i + 1:03d}",
                    "title": f"步骤 {i + 1}",
                    "start_time": max(anchor - 5.0, 0.0),
                    "end_time": anchor + 5.0,
                    "concise": concise,
                    "verbose": (
                        f"{str(item.get('reason', '')).strip()}；"
                        f"{str(item.get('visual_findings', '')).strip()}"
                    ).strip("；"),
                    "description": (
                        f"{str(item.get('reason', '')).strip()}；"
                        f"{str(item.get('visual_findings', '')).strip()}"
                    ).strip("；"),
                    "warnings": [],
                }
            )

    if not steps:
        for i, seg in enumerate(transcript_rows[:8]):
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            stime = _safe_float(seg.get("start_time"), 0.0)
            etime = _safe_float(seg.get("end_time"), stime)
            steps.append(
                {
                    "id": f"st_{i + 1:03d}",
                    "title": f"步骤 {i + 1}",
                    "start_time": stime,
                    "end_time": etime,
                    "concise": text[:40],
                    "verbose": text,
                    "description": text,
                    "warnings": [],
                }
            )

    start_time = min((_safe_float(s.get("start_time"), 0.0) for s in transcript_rows), default=0.0)
    end_time = max((_safe_float(s.get("end_time"), 0.0) for s in transcript_rows), default=0.0)

    return {
        "video_id": video_id,
        "branch": branch,
        "input_source": f"transcript + {('hierarchy' if branch.upper() == 'B' else 'supplemental_context')}",
        "start_time": start_time,
        "end_time": end_time,
        "chapters": [
            {
                "id": "ch_01",
                "title": "章节 1",
                "summary": "本章目标：完成本教程核心流程。",
                "start_time": start_time,
                "end_time": end_time,
                "step_ids": [s["id"] for s in steps],
            }
        ],
        "steps": steps,
        "warnings": [],
    }


def _render_workflow_markdown(workflow: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"# Workflow - {workflow['video_id']}")
    lines.append("")
    lines.append(f"- 路线：`A->{workflow['branch']}->C`")
    lines.append(f"- 章节数：{len(workflow.get('chapters', []))}")
    lines.append(f"- 步骤数：{len(workflow.get('steps', []))}")
    lines.append("")
    lines.append("## 章节摘要")
    lines.append("")
    for chapter in workflow.get("chapters", []):
        lines.append(
            f"- {chapter['id']} | {chapter['title']} | "
            f"{chapter['start_time']:.2f}s - {chapter['end_time']:.2f}s"
        )
        lines.append(f"  - {chapter['summary']}")
    lines.append("")
    lines.append("## 步骤清单")
    lines.append("")
    for step in workflow.get("steps", []):
        lines.append(
            f"### {step['id']} {step['title']} "
            f"({step['start_time']:.2f}s - {step['end_time']:.2f}s)"
        )
        lines.append(f"- concise: {step.get('concise', '')}")
        lines.append(f"- verbose: {step.get('verbose', '')}")
        warnings = step.get("warnings", [])
        if warnings:
            lines.append(f"- warnings: {'；'.join(warnings)}")
        lines.append("")
    if workflow.get("warnings"):
        lines.append("## 关键提醒")
        lines.append("")
        for warning in workflow["warnings"]:
            lines.append(f"- {warning}")
        lines.append("")
    return "\n".join(lines)


def run_module_c(
    video_id: str,
    branch: str,
    config_path: str | Path = "configs/default.yaml",
    allow_fallback: bool | None = None,
) -> Dict[str, Any]:
    branch = branch.upper()
    if branch not in {"B", "D"}:
        raise ValueError("branch must be B or D.")

    config = load_config(config_path)
    output_root = Path(config.get("output", {}).get("root_dir", "outputs")) / video_id
    output_cfg = config.get("output", {})
    module_c_cfg = config.get("module_c", {})
    input_cfg = module_c_cfg.get("input", {})
    generation_cfg = module_c_cfg.get("generation", {})
    config_allow_fallback = bool(generation_cfg.get("allow_fallback", False))
    effective_allow_fallback = config_allow_fallback if allow_fallback is None else bool(allow_fallback)

    prompt_cfg = module_c_cfg.get("prompt", {})
    module_c_output_cfg = module_c_cfg.get("output", {})

    transcript_path = output_root / str(input_cfg.get("transcript_file", "transcript.jsonl"))
    context_file = str(input_cfg.get("hierarchy_file", "hierarchy.json")) if branch == "B" else str(
        input_cfg.get("supplemental_file", "supplemental_context.json")
    )
    context_path = output_root / context_file

    if not transcript_path.exists():
        raise FileNotFoundError(f"transcript not found: {transcript_path}")
    if not context_path.exists():
        raise FileNotFoundError(f"context for branch {branch} not found: {context_path}")

    transcript_rows = _read_jsonl(transcript_path)
    with context_path.open("r", encoding="utf-8") as f:
        context_payload = json.load(f)

    transcript_lines = _format_transcript_lines(
        transcript_rows, max_chars=int(generation_cfg.get("transcript_max_chars", 18000))
    )
    context_json = _truncate_json_for_prompt(
        context_payload, max_chars=int(generation_cfg.get("context_max_chars", 12000))
    )

    system_prompt = str(prompt_cfg.get("system", "你是一位教程总结专家。"))
    user_template = str(prompt_cfg.get("user_template", ""))
    user_prompt = (
        user_template.replace("{branch}", branch)
        .replace("{transcript_lines}", transcript_lines)
        .replace("{context_json}", context_json)
    )

    provider_name, provider_cfg = _resolve_llm_provider_config(config)
    model_name = str(provider_cfg.get("models", {}).get("text", "gemini-3.1-pro-preview-all"))
    llm_raw_path = output_root / f"workflow_{branch.lower()}_llm_raw.json"

    llm_text = ""
    repaired_text = ""
    raw: Dict[str, Any] | None = None

    def _write_llm_debug_payload() -> None:
        payload = {
            "video_id": video_id,
            "branch": branch,
            "provider": provider_name,
            "model": model_name,
            "used_fallback": bool(model_error) and effective_allow_fallback,
            "model_error": model_error,
            "llm_text": llm_text,
            "repaired_text": repaired_text,
            "parsed_json": raw if isinstance(raw, dict) else None,
        }
        write_json(llm_raw_path, payload)

    print(f"[ModuleC] Start video_id={video_id}, branch={branch}", flush=True)
    print("[ModuleC] Step 1/3: generating workflow with LLM...", flush=True)
    model_error = ""
    try:
        llm_text = _chat_completion(
            provider_cfg=provider_cfg,
            model=model_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=float(generation_cfg.get("temperature", 0.2)),
            max_tokens=int(generation_cfg.get("max_output_tokens", 2200)),
        )
        try:
            raw = json.loads(_extract_json_object(llm_text))
        except Exception:
            repaired_text = _repair_json_with_llm(provider_cfg=provider_cfg, model=model_name, broken_json=llm_text)
            raw = json.loads(_extract_json_object(repaired_text))
        workflow = _normalize_workflow(video_id=video_id, branch=branch, transcript_rows=transcript_rows, raw=raw)
    except Exception as e:  # noqa: BLE001
        model_error = str(e)
        if not effective_allow_fallback:
            _write_llm_debug_payload()
            raise RuntimeError(
                f"Module C generation failed for video_id={video_id}, branch={branch}: {model_error}. "
                "Fallback is disabled. Re-run with --allow-fallback to force degraded output."
            ) from e
        print(f"[ModuleC] WARNING: model generation failed, fallback enabled: {model_error}", flush=True)
        workflow = _build_fallback_workflow(
            video_id=video_id,
            branch=branch,
            transcript_rows=transcript_rows,
            context_payload=context_payload,
        )
    _write_llm_debug_payload()
    print("[ModuleC] Step 1/3 done", flush=True)

    print("[ModuleC] Step 2/3: writing workflow json...", flush=True)
    default_workflow_json = output_root / str(output_cfg.get("workflow_json", "workflow.json"))
    branch_workflow_json = output_root / f"workflow_{branch.lower()}.json"
    write_json(default_workflow_json, workflow)
    if bool(module_c_output_cfg.get("write_branch_variant", True)):
        write_json(branch_workflow_json, workflow)
    print("[ModuleC] Step 2/3 done", flush=True)

    print("[ModuleC] Step 3/3: writing workflow markdown...", flush=True)
    markdown = _render_workflow_markdown(workflow)
    default_workflow_md = output_root / str(output_cfg.get("workflow_md", "workflow.md"))
    branch_workflow_md = output_root / f"workflow_{branch.lower()}.md"
    default_workflow_md.parent.mkdir(parents=True, exist_ok=True)
    default_workflow_md.write_text(markdown, encoding="utf-8")
    if bool(module_c_output_cfg.get("write_branch_variant", True)):
        branch_workflow_md.write_text(markdown, encoding="utf-8")
    print("[ModuleC] Step 3/3 done", flush=True)

    return {
        "video_id": video_id,
        "branch": branch,
        "workflow_json": str(default_workflow_json),
        "workflow_md": str(default_workflow_md),
        "workflow_json_branch": str(branch_workflow_json),
        "workflow_md_branch": str(branch_workflow_md),
        "llm_raw_json": str(llm_raw_path),
        "chapter_count": len(workflow.get("chapters", [])),
        "step_count": len(workflow.get("steps", [])),
        "used_fallback": bool(model_error) and effective_allow_fallback,
        "model_error": model_error,
    }
