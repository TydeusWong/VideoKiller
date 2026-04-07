from __future__ import annotations

import argparse
import json

from src.ingest.module_a import run_module_a
from src.note.module_c import run_module_c
from src.structure.module_d import run_module_d


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VideoKiller pipeline entry.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    parse_parser = subparsers.add_parser("parse", help="Run module A video parsing.")
    parse_parser.add_argument("--video", required=True, help="Path to source video.")
    parse_parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to config yaml file.",
    )

    enrich_parser = subparsers.add_parser(
        "enrich-visual-context",
        help="Run module D visual supplemental extraction.",
    )
    enrich_parser.add_argument("--video-id", required=True, help="Video ID under outputs/<video_id>.")
    enrich_parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to config yaml file.",
    )

    workflow_parser = subparsers.add_parser(
        "build-workflow",
        help="Run module C workflow generation.",
    )
    workflow_parser.add_argument("--video-id", required=True, help="Video ID under outputs/<video_id>.")
    workflow_parser.add_argument(
        "--branch",
        required=True,
        choices=["B", "D", "b", "d"],
        help="Route branch: B or D.",
    )
    workflow_parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to config yaml file.",
    )
    workflow_parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Allow degraded fallback output when model generation fails.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "parse":
        result = run_module_a(video_path=args.video, config_path=args.config)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "enrich-visual-context":
        result = run_module_d(video_id=args.video_id, config_path=args.config)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "build-workflow":
        result = run_module_c(
            video_id=args.video_id,
            branch=args.branch,
            config_path=args.config,
            allow_fallback=bool(args.allow_fallback),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
