from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluation import aggregate_role_evaluations, discover_role_packs, evaluate_role_pack


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate ranker portability across multiple role packs.")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument(
        "--roles-dir",
        default=str(Path(__file__).resolve().parent / "role_packs"),
        help="Directory containing role-pack markdown files and matching yaml/json configs",
    )
    parser.add_argument("--role", action="append", default=[], help="Optional role-pack stem(s) to evaluate")
    parser.add_argument("--shortlist-k", type=int, default=1000, help="Shortlist size for each evaluation run")
    parser.add_argument("--top-k", type=int, default=20, help="Top-K slice used for summary metrics")
    parser.add_argument("--cross-encoder-top-k", type=int, default=100, help="Top-N slice for cross-encoder reranking")
    parser.add_argument("--model-cache-dir", default="", help="Optional local model cache directory")
    parser.add_argument("--out", default="", help="Optional path to write full JSON results")
    parser.add_argument(
        "--disable-aux-rerankers",
        action="store_true",
        help="Skip pseudo-label prototype, pairwise, and feature-calibrator rerankers",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    role_filter = set(args.role)
    role_packs = discover_role_packs(args.roles_dir)
    if role_filter:
        role_packs = [role_pack for role_pack in role_packs if role_pack.name in role_filter]
    if not role_packs:
        raise SystemExit("No role packs found to evaluate.")

    results = []
    for role_pack in role_packs:
        result = evaluate_role_pack(
            candidates_path=args.candidates,
            role_pack=role_pack,
            shortlist_k=args.shortlist_k,
            top_k=args.top_k,
            cross_encoder_top_k=args.cross_encoder_top_k,
            model_cache_dir=args.model_cache_dir or None,
            disable_aux_rerankers=args.disable_aux_rerankers,
        )
        results.append(result)
        summary = result["summary"]
        print(
            f"{role_pack.name}: alignment={summary['role_alignment_proxy']:.4f} "
            f"fit@{summary['top_k']}={summary['proxy_fit_rate']:.4f} "
            f"strong_fit@{summary['top_k']}={summary['strong_fit_rate']:.4f} "
            f"cluster_doc={summary['avg_cluster_doc_rate']:.4f} "
            f"negative_title={summary['negative_title_rate']:.4f}"
        )

    aggregate = aggregate_role_evaluations(results)
    print(
        f"aggregate: roles={aggregate['roles']} "
        f"alignment={aggregate['avg_role_alignment_proxy']:.4f} "
        f"fit={aggregate['avg_proxy_fit_rate']:.4f} "
        f"strong_fit={aggregate['avg_strong_fit_rate']:.4f}"
    )

    payload = {
        "aggregate": aggregate,
        "results": results,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
