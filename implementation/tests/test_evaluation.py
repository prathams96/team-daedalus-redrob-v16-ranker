from __future__ import annotations

import json
import sys
import tempfile
import unittest
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMPL_ROOT = ROOT / "implementation"
sys.path.insert(0, str(IMPL_ROOT))

from src.evaluation import aggregate_role_evaluations, discover_role_packs, evaluate_role_pack  # noqa: E402
from src.experiments import evaluate_anchor_labels  # noqa: E402
from src.jd_parser import parse_jd  # noqa: E402


class EvaluationTests(unittest.TestCase):
    def test_discover_role_packs_finds_multiple_roles(self) -> None:
        packs = discover_role_packs(str(IMPL_ROOT / "role_packs"))
        names = {pack.name for pack in packs}
        self.assertIn("search_relevance_engineer", names)
        self.assertIn("recommendation_ml_engineer", names)
        self.assertGreaterEqual(len(packs), 4)

    def test_evaluate_role_pack_returns_summary(self) -> None:
        sample_candidates = json.loads((ROOT / "sample_candidates.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmpdir:
            sample_jsonl = Path(tmpdir) / "sample.jsonl"
            with sample_jsonl.open("w", encoding="utf-8") as handle:
                for row in sample_candidates[:25]:
                    handle.write(json.dumps(row) + "\n")

            packs = discover_role_packs(str(IMPL_ROOT / "role_packs"))
            role_pack = next(pack for pack in packs if pack.name == "recommendation_ml_engineer")
            result = evaluate_role_pack(
                candidates_path=str(sample_jsonl),
                role_pack=role_pack,
                shortlist_k=20,
                top_k=10,
                cross_encoder_top_k=10,
                model_cache_dir=None,
            )

        self.assertEqual(result["role_pack"], "recommendation_ml_engineer")
        summary = result["summary"]
        self.assertEqual(summary["top_k"], 10)
        self.assertIn("role_alignment_proxy", summary)
        self.assertIn("cluster_doc_rates", summary)
        self.assertLessEqual(summary["role_alignment_proxy"], 1.0)
        self.assertGreaterEqual(summary["role_alignment_proxy"], 0.0)
        self.assertEqual(len(summary["top_candidates"]), min(10, len(sample_candidates[:25]), 10))

        aggregate = aggregate_role_evaluations([result])
        self.assertEqual(aggregate["roles"], 1)
        self.assertIn("avg_role_alignment_proxy", aggregate)

    def test_role_pack_override_replaces_required_skill_clusters(self) -> None:
        spec = parse_jd(
            str(IMPL_ROOT / "role_packs" / "ml_platform_engineer.md"),
            override={"required_skill_clusters": {"serving": ["model serving"], "platform": ["airflow"]}},
        )
        self.assertEqual(set(spec.required_skill_clusters), {"serving", "platform"})

    def test_anchor_label_metrics_use_validation_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ranked_path = Path(tmpdir) / "ranked.csv"
            labels_path = Path(tmpdir) / "labels.csv"
            with ranked_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["candidate_id", "rank", "score", "reasoning"])
                writer.writerow(["CAND_0000001", 1, "0.9", ""])
                writer.writerow(["CAND_0000002", 2, "0.8", ""])
                writer.writerow(["CAND_0000003", 3, "0.7", ""])
            with labels_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["candidate_id", "label", "notes"])
                writer.writerow(["CAND_0000001", "Strong Fit", ""])
                writer.writerow(["CAND_0000002", "Honeypot/Trap", ""])
                writer.writerow(["CAND_0000003", "Borderline", ""])
                writer.writerow(["CAND_0000004", "", "unlabeled rows are ignored"])

            metrics = evaluate_anchor_labels(ranked_path=str(ranked_path), labels_path=str(labels_path))

        self.assertEqual(metrics["label_counts"]["Strong Fit"], 1)
        self.assertEqual(metrics["label_counts"]["Honeypot/Trap"], 1)
        self.assertEqual(metrics["honeypot_trap_count_at_100"], 1)
        self.assertGreater(metrics["ndcg_at_10"], 0.0)
        self.assertLessEqual(metrics["strong_or_borderline_precision_at_100"], 1.0)


if __name__ == "__main__":
    unittest.main()
