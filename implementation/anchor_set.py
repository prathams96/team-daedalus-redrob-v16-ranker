#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.experiments import evaluate_anchor_labels, export_anchor_set


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export and evaluate a validation-only candidate anchor set.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser("export", help="Export candidates for manual anchor-set labeling")
    export_parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    export_parser.add_argument("--jd", required=True, help="Path to job description markdown")
    export_parser.add_argument("--config", default="", help="Optional YAML or JSON override config")
    export_parser.add_argument("--shortlist-k", type=int, default=1000, help="Shortlist size for ranking before sampling")
    export_parser.add_argument("--cross-encoder-top-k", type=int, default=100, help="Top-N slice for cross-encoder reranking")
    export_parser.add_argument("--model-cache-dir", default="", help="Optional local model cache directory")
    export_parser.add_argument("--size", type=int, default=200, help="Number of anchor candidates to export")
    export_parser.add_argument("--out", required=True, help="Review CSV with candidate evidence")
    export_parser.add_argument("--labels-out", required=True, help="Blank labels CSV to fill manually")

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a ranked output against filled anchor labels")
    eval_parser.add_argument("--ranked", required=True, help="Submission CSV or debug JSON containing candidate_id/rank")
    eval_parser.add_argument("--labels", required=True, help="Filled labels CSV from anchor export")
    eval_parser.add_argument("--out", default="", help="Optional path to write JSON metrics")

    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.command == "export":
        summary = export_anchor_set(
            candidates_path=args.candidates,
            jd_path=args.jd,
            config_path=args.config,
            out_path=args.out,
            labels_out_path=args.labels_out,
            shortlist_k=args.shortlist_k,
            cross_encoder_top_k=args.cross_encoder_top_k,
            model_cache_dir=args.model_cache_dir or None,
            size=args.size,
        )
        print(json.dumps(summary, indent=2))
        return

    metrics = evaluate_anchor_labels(
        ranked_path=args.ranked,
        labels_path=args.labels,
        out_path=args.out or None,
    )
    if not args.out:
        print(json.dumps(metrics, indent=2))
    else:
        print(f"Wrote anchor metrics to {Path(args.out)}")


if __name__ == "__main__":
    main()
