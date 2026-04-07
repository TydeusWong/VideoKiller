# VideoKiller

[中文](#中文说明) | [English](#english)

VideoKiller 是一个将教程视频转换为结构化流程文档的 Python Pipeline。  
VideoKiller is a Python pipeline that converts tutorial videos into structured, reviewable workflows.

---

## 中文说明

### 项目简介

VideoKiller 面向 SOP/培训场景，自动从视频中提取转录与视觉补充信息，并生成可回看、可执行的流程文档：

- `workflow.json`：结构化结果（章节、步骤、时间戳）
- `workflow.md`：可读版流程文档

### 主要特性

- 模块 A：视频解析（抽帧、关键帧、带时间戳转录）
- 模块 D：基于转录挖掘视觉缺失点并生成补充上下文
- 模块 C：融合证据生成章节化工作流
- 支持分支路由：`B` 或 `D`（便于路线对比）

### 项目结构

```text
VideoKiller/
├─ src/
│  ├─ ingest/        # 视频/音频/转录
│  ├─ parse/         # 抽帧与关键帧
│  ├─ structure/     # 视觉补充（模块 D）
│  ├─ note/          # 工作流生成（模块 C）
│  └─ common/        # 配置、IO、通用模型
├─ configs/          # 配置文件
├─ videos/           # 本地输入视频
└─ outputs/          # 输出产物（已 gitignore）
```

### 环境要求

- Python 3.11（推荐）
- 已安装 FFmpeg 且可在命令行中调用（音频抽取需要）
- 支持 CPU 运行，GPU 可选

### 安装

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 配置

1) 复制环境变量模板：

```bash
copy .env.example .env
```

2) 在 `.env` 中填写真实密钥：

```env
GEMINI_API_KEY=your_gemini_api_key_here
DASHSCOPE_API_KEY=your_dashscope_api_key_here
```

3) 默认运行配置：

- `configs/default.yaml`

> API Key 会优先从环境变量（含 `.env`）读取，请勿将真实密钥提交到仓库。

### 使用方式（A -> D -> C）

假设输入视频为 `videos/test_compressed.mp4`，其 `video_id` 为 `test_compressed`。

1) 解析视频（A）：

```bash
python -m src.main parse --video "videos/test_compressed.mp4" --config "configs/default.yaml"
```

2) 补充视觉上下文（D）：

```bash
python -m src.main enrich-visual-context --video-id test_compressed --config "configs/default.yaml"
```

3) 生成工作流（C）：

```bash
python -m src.main build-workflow --video-id test_compressed --branch D --config "configs/default.yaml"
```

### 输出说明

产物位于 `outputs/<video_id>/`，常见文件包括：

- `transcript.jsonl`
- `keyframes.json`
- `supplemental_context.json`
- `workflow.json`
- `workflow.md`
- `workflow_d.json` / `workflow_d.md`（分支版本）

### Git 上传注意

- `.env`、`outputs/`、`References/`、`todolist.md` 已加入 `.gitignore`
- 如果密钥曾暴露，建议在云平台先轮换再公开仓库

---

## English

### Overview

VideoKiller turns tutorial videos into structured workflow documents for SOP/training scenarios.  
It extracts transcript + visual supplemental context, then generates:

- `workflow.json` (structured output with chapters/steps/timestamps)
- `workflow.md` (human-readable workflow notes)

### Key Features

- Module A: video parsing (frame sampling, keyframe selection, timestamped transcript)
- Module D: visual gap mining and supplemental context generation
- Module C: workflow generation from transcript + context
- Branch routing support: `B` or `D` for route comparison

### Project Structure

```text
VideoKiller/
├─ src/
│  ├─ ingest/
│  ├─ parse/
│  ├─ structure/
│  ├─ note/
│  └─ common/
├─ configs/
├─ videos/
└─ outputs/
```

### Requirements

- Python 3.11 (recommended)
- FFmpeg in PATH (required for audio extraction)
- CPU is supported; GPU is optional

### Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### Configuration

1) Copy env template:

```bash
copy .env.example .env
```

2) Fill real API keys in `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
DASHSCOPE_API_KEY=your_dashscope_api_key_here
```

3) Default runtime config:

- `configs/default.yaml`

### Usage (A -> D -> C)

```bash
python -m src.main parse --video "videos/test_compressed.mp4" --config "configs/default.yaml"
python -m src.main enrich-visual-context --video-id test_compressed --config "configs/default.yaml"
python -m src.main build-workflow --video-id test_compressed --branch D --config "configs/default.yaml"
```

### Outputs

Generated under `outputs/<video_id>/`, including:

- `transcript.jsonl`
- `keyframes.json`
- `supplemental_context.json`
- `workflow.json`
- `workflow.md`

### License

Add your preferred license (for example MIT) before public release.
