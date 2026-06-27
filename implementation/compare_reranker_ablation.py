#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.experiments import compare_aux_reranker_ablation


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare full v14 reranking against pseudo-label auxiliary ablation.")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--jd", required=True, help="Path to job description markdown")
    parser.add_argument("--config", default="", help="Optional YAML or JSON override config")
    parser.add_argument("--shortlist-k", type=int, default=1000, help="Shortlist size for Stage B reranking")
    parser.add_argument("--cross-encoder-top-k", type=int, default=100, help="Top-N slice for cross-encoder reranking")
    parser.add_argument("--model-cache-dir", default="", help="Optional local model cache directory")
    parser.add_argument("--top-k", type=int, default=100, help="Top-K slice to compare")
    parser.add_argument("--out", required=True, help="Path to write JSON comparison report")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    report = compare_aux_reranker_ablation(
        candidates_path=args.candidates,
        jd_path=args.jd,
        config_path=args.config,
        shortlist_k=args.shortlist_k,
        cross_encoder_top_k=args.cross_encoder_top_k,
        model_cache_dir=args.model_cache_dir or None,
        top_k=args.top_k,
    )
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"overlap@{report['top_k']}={report['overlap_at_k']:.4f} "
        f"rank_corr={report['rank_correlation_on_overlap']:.4f} "
        f"baseline={report['timings'].get('baseline_total_seconds', 0.0):.3f}s "
        f"ablation={report['timings'].get('ablation_total_seconds', 0.0):.3f}s"
    )


if __name__ == "__main__":
    main()
