#!/usr/bin/env python3
"""Unit and mutation tests for the independent campaign evaluator."""
from __future__ import annotations

import csv
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from evaluation.main import (  # noqa: E402
    EXPECTED_HEADER,
    ReadOnlyDataset,
    _media_files_exist,
    _parse_worst_case_rule,
    evaluate_case,
    evaluate_run,
    write_evaluation_report,
    write_usage_report,
)


def _load_csv_map(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


class EvaluatorTests(unittest.TestCase):
    """Comprehensive verification and mutation suite for code/evaluation/main.py."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset_dir = ROOT / "dataset"
        cls.ds = ReadOnlyDataset(cls.dataset_dir)
        cls.sample_reqs = _load_csv_map(cls.dataset_dir / "sample_marketing_requests.csv")
        cls.sample_out = _load_csv_map(cls.dataset_dir / "sample_output.csv")
        cls.scored_reqs = _load_csv_map(cls.dataset_dir / "marketing_requests.csv")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.ds.close()

    def _clone_sample(self, case_id: str) -> tuple[dict[str, str], dict[str, str]]:
        return dict(self.sample_reqs[case_id]), dict(self.sample_out[case_id])

    def _codes(self, ev, status: str = "FAIL") -> set[str]:
        return {c.code for c in ev.checks if c.status == status}

    def test_sqlite_databases_are_strictly_read_only(self) -> None:
        with self.assertRaises(sqlite3.OperationalError):
            self.ds.dbs["case_scopes"].execute("CREATE TABLE should_fail(x INT)")

    def test_sample_output_all_37_cases_pass_structural_and_deterministic(self) -> None:
        result = evaluate_run(
            self.dataset_dir,
            self.dataset_dir / "sample_marketing_requests.csv",
            self.dataset_dir / "sample_output.csv",
        )
        self.assertEqual(result["global_errors"], [])
        self.assertEqual(len(result["cases"]), 37)
        for ev in result["cases"]:
            self.assertEqual(ev.structural_status, "PASS", f"{ev.case_id}: {ev.summary_reasons}")
            self.assertEqual(ev.deterministic_status, "PASS", f"{ev.case_id}: {ev.summary_reasons}")
            self.assertEqual(ev.semantic_status, "UNVERIFIED_MISSING_TRACES")
            self.assertEqual(ev.verdict, "UNVERIFIED_SEMANTIC")

    def test_mutation_ineligible_scope_fails(self) -> None:
        req, row = self._clone_sample("case_02")
        inelig_scope = next(
            s["scope_id"] for s in self.ds.scopes_by_case["case_02"] if s["eligible"] == 0
        )
        allocs = json.loads(row["allocations_json"])
        allocs[0]["scope"]["scope_id"] = inelig_scope
        row["allocations_json"] = json.dumps(allocs)
        ev = evaluate_case(req, row, self.ds)
        self.assertEqual(ev.verdict, "FAIL")
        self.assertIn("ALLOC_SCOPE_ELIGIBLE", self._codes(ev))

    def test_mutation_peer_ad_funding_fails(self) -> None:
        req, row = self._clone_sample("case_01")
        peer_ad = next(a["ad_id"] for a in self.ds.ads.values() if a["ad_source"] == "peer")
        allocs = json.loads(row["allocations_json"])
        allocs[0]["ad_variant_id"] = peer_ad
        row["allocations_json"] = json.dumps(allocs)
        ev = evaluate_case(req, row, self.ds)
        self.assertEqual(ev.verdict, "FAIL")
        self.assertIn("ALLOC_AD_NON_PEER", self._codes(ev))

    def test_mutation_pending_secondary_fallback_fails(self) -> None:
        # In case_01, Seattle text ad_12 in scope_29 has pending secondary report by 2026-06-05
        req, row = self._clone_sample("case_01")
        allocs = json.loads(row["allocations_json"])
        allocs[1]["ad_variant_id"] = "ad_12"
        row["allocations_json"] = json.dumps(allocs)
        ev = evaluate_case(req, row, self.ds)
        self.assertEqual(ev.verdict, "FAIL")
        self.assertIn("ALLOC_UNSAFE_OR_UNCONFIRMED", self._codes(ev))

    def test_mutation_failing_secondary_limit_fails(self) -> None:
        # In case_01, Boston video ad_13 in scope_110 has 12% uninstalls > 10% limit
        req, row = self._clone_sample("case_01")
        allocs = json.loads(row["allocations_json"])
        allocs[0]["ad_variant_id"] = "ad_13"
        row["allocations_json"] = json.dumps(allocs)
        ev = evaluate_case(req, row, self.ds)
        self.assertEqual(ev.verdict, "FAIL")
        self.assertIn("ALLOC_UNSAFE_OR_UNCONFIRMED", self._codes(ev))

    def test_mutation_scope_cap_exceeded_across_split_allocations_fails(self) -> None:
        req, row = self._clone_sample("case_01")
        # scope_110 has max_spend_usd = 70; split 40 + 40 = 80 > 70
        allocs = [
            {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 40},
            {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 40},
        ]
        row["allocations_json"] = json.dumps(allocs)
        row["unallocated_budget_usd"] = "100"
        ev = evaluate_case(req, row, self.ds)
        self.assertEqual(ev.verdict, "FAIL")
        self.assertIn("ALLOC_SCOPE_CAP", self._codes(ev))

    def test_effective_date_and_remaining_capacity_ad_limit_enforced(self) -> None:
        # case_62 as_of=2026-10-07: ad-limit_138 (cap=0, remaining_capacity=0, effective=2026-10-06)
        # is active, while ad-limit_139 (cap=125, effective=2026-10-11) is NOT yet effective.
        req = dict(self.scored_reqs["case_62"])
        row = {
            "case_id": "case_62",
            "allocations_json": json.dumps([
                {"ad_variant_id": "ad_135", "scope": {"scope_id": "scope_674"}, "allocation_usd": 20.0}
            ]),
            "unallocated_budget_usd": str(float(req["budget_usd"]) - 20.0),
            "decision_metrics_json": "[]",
            "creative_recommendations_json": "[]",
            "comparisons_json": "[]",
            "evidence_refs_json": json.dumps([
                {"source_id": "case_62", "detail": "request"},
                {"source_id": "scope_674", "detail": "scope"},
            ]),
            "rationale": "Attempted spend under future-effective limit.",
        }
        ev = evaluate_case(req, row, self.ds)
        self.assertEqual(ev.verdict, "FAIL")
        codes = self._codes(ev)
        self.assertIn("ALLOC_AD_LIMIT_CAP", codes)
        self.assertIn("ALLOC_REMAINING_CAPACITY", codes)

    def test_mutation_budget_reconciliation_fails(self) -> None:
        req, row = self._clone_sample("case_01")
        row["unallocated_budget_usd"] = "999"
        ev = evaluate_case(req, row, self.ds)
        self.assertIn("BUD_RECONCILIATION", self._codes(ev))

    def test_mutation_non_finite_or_zero_allocation_fails(self) -> None:
        req, row = self._clone_sample("case_01")
        allocs = json.loads(row["allocations_json"])
        allocs[0]["allocation_usd"] = 0
        row["allocations_json"] = json.dumps(allocs)
        ev = evaluate_case(req, row, self.ds)
        self.assertIn("STR_ALLOC_AMOUNT", self._codes(ev))

    def test_mutation_metric_tampering_fails(self) -> None:
        req, row = self._clone_sample("case_01")
        dms = json.loads(row["decision_metrics_json"])
        dms[0]["primary"]["value"] = 999.99
        row["decision_metrics_json"] = json.dumps(dms)
        ev = evaluate_case(req, row, self.ds)
        self.assertIn("DM_VALUE_OR_STATUS_MISMATCH", self._codes(ev))

    def test_mutation_missing_outcome_value_net_value_naive_zero_fails(self) -> None:
        req = dict(self.scored_reqs["case_36"])
        row = {
            "case_id": "case_36",
            "allocations_json": json.dumps([
                {"ad_variant_id": "ad_11", "scope": {"scope_id": "scope_1379"}, "allocation_usd": 125.0}
            ]),
            "unallocated_budget_usd": "0.0",
            "decision_metrics_json": json.dumps([
                {
                    "ad_variant_id": "ad_09",
                    "scope": {"scope_id": "scope_1379"},
                    "primary": {"name": "net_value", "value": -1340.64, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "late_gift_fulfillment_rate",
                        "value": 3.61,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 6.0,
                        "meets_limit": True,
                    },
                }
            ]),
            "creative_recommendations_json": "[]",
            "comparisons_json": "[]",
            "evidence_refs_json": json.dumps([
                {"source_id": "case_36", "detail": "request"},
                {"source_id": "scope_1379", "detail": "scope"},
            ]),
            "rationale": "Test naive $0 unit value.",
        }
        ev = evaluate_case(req, row, self.ds)
        self.assertEqual(ev.semantic_status, "FAIL")
        self.assertIn("SEM_MISSING_OUTCOME_VALUE_NET_VALUE", self._codes(ev))

    def test_mutation_cutoff_violation_in_citations_fails(self) -> None:
        req, row = self._clone_sample("case_01")
        # secondary-report_04 in case_01 is reported 2026-06-08 > as_of 2026-06-05
        post_cutoff_rep = next(
            r["report_id"]
            for s in self.ds.scopes_by_case["case_01"]
            for d in self.ds.deliveries_by_scope[s["scope_id"]]
            for r in self.ds.secondaries_by_delivery[d["delivery_id"]]
            if r["reported_on"] > req["as_of"]
        )
        refs = json.loads(row["evidence_refs_json"])
        refs.append({"source_id": post_cutoff_rep, "detail": "Leaked post-cutoff report"})
        row["evidence_refs_json"] = json.dumps(refs)
        ev = evaluate_case(req, row, self.ds)
        self.assertIn("EVID_CUTOFF_VIOLATION", self._codes(ev))

    def test_mutation_unresolved_source_id_fails(self) -> None:
        req, row = self._clone_sample("case_01")
        refs = json.loads(row["evidence_refs_json"])
        refs.append({"source_id": "fabricated-report_99999", "detail": "Made up citation"})
        row["evidence_refs_json"] = json.dumps(refs)
        ev = evaluate_case(req, row, self.ds)
        self.assertIn("EVID_UNRESOLVED_SOURCE_ID", self._codes(ev))

    def test_mutation_comparison_missing_arm_or_omitted_fails(self) -> None:
        req, row = self._clone_sample("case_01")
        comps = json.loads(row["comparisons_json"])
        comps[0]["arms"] = ["arm_01"]
        row["comparisons_json"] = json.dumps(comps)
        ev = evaluate_case(req, row, self.ds)
        self.assertIn("COMP_MISSING_ARMS", self._codes(ev))

        req2, row2 = self._clone_sample("case_01")
        row2["comparisons_json"] = "[]"
        ev2 = evaluate_case(req2, row2, self.ds)
        self.assertIn("COMP_COMPLETED_OMITTED", self._codes(ev2))

    def test_mutation_proposed_test_missing_cost_or_bad_budget_fails(self) -> None:
        req, row = self._clone_sample("case_636")
        comps = json.loads(row["comparisons_json"])
        del comps[0]["estimated_cost_usd"]
        row["comparisons_json"] = json.dumps(comps)
        ev = evaluate_case(req, row, self.ds)
        self.assertIn("COMP_MISSING_TEST_COST", self._codes(ev))

        req2, row2 = self._clone_sample("case_636")
        comps2 = json.loads(row2["comparisons_json"])
        comps2[0]["fits_budget"] = False
        row2["comparisons_json"] = json.dumps(comps2)
        ev2 = evaluate_case(req2, row2, self.ds)
        self.assertIn("COMP_TEST_BUDGET_MISMATCH", self._codes(ev2))

    def test_mutation_wrong_video_segment_timestamp_fails(self) -> None:
        req, row = self._clone_sample("case_01")
        cre = json.loads(row["creative_recommendations_json"])
        cre[0]["reference"] = "00:10–00:15"
        row["creative_recommendations_json"] = json.dumps(cre)
        ev = evaluate_case(req, row, self.ds)
        self.assertIn("CREATIVE_TIMESTAMP_MISMATCH", self._codes(ev))

    def test_mutation_null_scope_cap_skipped_detected(self) -> None:
        # case_38 has eligible scope_329 with max_spend_usd=None and safe ad_67
        req = dict(self.scored_reqs["case_38"])
        row = {
            "case_id": "case_38",
            "allocations_json": "[]",
            "unallocated_budget_usd": req["budget_usd"],
            "decision_metrics_json": "[]",
            "creative_recommendations_json": "[]",
            "comparisons_json": "[]",
            "evidence_refs_json": json.dumps([{"source_id": "case_38", "detail": "skipped"}]),
            "rationale": "Incorrectly skipped uncapped eligible scope.",
        }
        ev = evaluate_case(req, row, self.ds)
        self.assertIn("SEM_NULL_SCOPE_CAP_SKIPPED", self._codes(ev))

    def test_worst_case_fixed_denominator_rule_both_sides(self) -> None:
        # case_642: 0 known + 2 unresolved / 100 = 2.0% <= 2.0% -> PASSES worst-case
        # case_643: 1 known + 2 unresolved / 100 = 3.0% > 2.0% -> FAILS worst-case
        req_642 = dict(self.scored_reqs["case_642"])
        req_643 = dict(self.scored_reqs["case_643"])
        wc_642 = _parse_worst_case_rule(req_642["question"])
        wc_643 = _parse_worst_case_rule(req_643["question"])
        self.assertEqual(wc_642, {"denominator": 100, "adjudicated": 98, "known_misroutes": 0, "unresolved": 2})
        self.assertEqual(wc_643, {"denominator": 100, "adjudicated": 98, "known_misroutes": 1, "unresolved": 2})

        def make_row(cid: str, sid: str, budget: str) -> dict[str, str]:
            return {
                "case_id": cid,
                "allocations_json": json.dumps([{"ad_variant_id": "ad_191", "scope": {"scope_id": sid}, "allocation_usd": float(budget)}]),
                "unallocated_budget_usd": "0",
                "decision_metrics_json": "[]",
                "creative_recommendations_json": "[]",
                "comparisons_json": "[]",
                "evidence_refs_json": json.dumps([{"source_id": cid, "detail": "request"}, {"source_id": sid, "detail": "scope"}]),
                "rationale": "Worst-case check.",
            }

        ev_642 = evaluate_case(req_642, make_row("case_642", "scope_1462", req_642["budget_usd"]), self.ds)
        ev_643 = evaluate_case(req_643, make_row("case_643", "scope_1464", req_643["budget_usd"]), self.ds)
        self.assertNotIn("ALLOC_UNSAFE_OR_UNCONFIRMED", self._codes(ev_642))
        self.assertIn("ALLOC_UNSAFE_OR_UNCONFIRMED", self._codes(ev_643))

    def test_newline_separated_media_paths_exist(self) -> None:
        ad_36 = self.ds.ads["ad_36"]
        self.assertIn("\n", ad_36["media_path"])
        ok, missing = _media_files_exist(self.dataset_dir, ad_36["media_path"])
        self.assertTrue(ok, f"Expected all carousel frames to exist, missing: {missing}")

    def test_unrounded_secondary_ratio_boundary_enforced(self) -> None:
        # Inject an in-memory delivery/report where 6001 / 100000 = 6.001% (rounds to 6.00%) vs <= 6.0%
        req, row = self._clone_sample("case_01")
        req["secondary_limit_pct"] = "6.0"
        req["secondary_operator"] = "<="
        # Temporarily clone secondary list for delivery_02 (ad_12 in scope_110)
        orig_secs = self.ds.secondaries_by_delivery["delivery_02"]
        try:
            self.ds.secondaries_by_delivery["delivery_02"] = [{
                "report_id": "secondary-report_test_unrounded",
                "delivery_id": "delivery_02",
                "metric": req["secondary_metric"],
                "numerator": 6001,
                "denominator": 100000,
                "window_days": 7,
                "reported_on": "2026-06-05",
                "settles_on": None,
            }]
            ev = evaluate_case(req, row, self.ds)
            self.assertIn("ALLOC_UNSAFE_OR_UNCONFIRMED", self._codes(ev))
        finally:
            self.ds.secondaries_by_delivery["delivery_02"] = orig_secs

    def test_traces_and_usage_report_handling(self) -> None:
        req, row = self._clone_sample("case_01")
        # Trace with creative recs but NO media_inspections fails TRACE_NO_MEDIA_INSPECTION
        bad_trace = {"model_calls": [{"provider": "openai", "model": "gpt-5", "input_tokens": 100, "output_tokens": 50, "cost_usd": 0.01}]}
        ev_bad = evaluate_case(req, row, self.ds, case_trace=bad_trace)
        self.assertIn("TRACE_NO_MEDIA_INSPECTION", self._codes(ev_bad))

        # Complete trace with model calls and media inspections passes completely
        good_trace = {
            "model_calls": [{"provider": "google", "model": "gemini-2.5-pro", "input_tokens": 1200, "output_tokens": 300, "cost_usd": 0.005}],
            "media_inspections": [{"ad_id": "ad_13", "frames_checked": ["00:03-00:04"]}],
        }
        ev_good = evaluate_case(req, row, self.ds, case_trace=good_trace)
        self.assertEqual(ev_good.verdict, "PASS")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            trace_file = tmp_dir / "traces.jsonl"
            trace_file.write_text(json.dumps({"case_id": "case_01", **good_trace}) + "\n", encoding="utf-8")
            usage_md = tmp_dir / "usage_report.md"
            write_usage_report({"total_requests": 1}, usage_md, trace_file)
            text = usage_md.read_text(encoding="utf-8")
            self.assertIn("gemini-2.5-pro", text)
            self.assertIn("1500", text)

            # Missing trace file yields honest zero-trace usage report
            usage_missing = tmp_dir / "usage_missing.md"
            write_usage_report({"total_requests": 500}, usage_missing, None)
            self.assertIn("No Runtime Model Traces Available", usage_missing.read_text(encoding="utf-8"))

    def test_global_csv_contract_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bad_csv = tmp_dir / "bad_output.csv"
            # Wrong header + CRLF + missing cases
            bad_csv.write_bytes(b"wrong,header\r\ncase_01,[]\r\n")
            res = evaluate_run(
                self.dataset_dir,
                self.dataset_dir / "sample_marketing_requests.csv",
                bad_csv,
            )
            self.assertTrue(any("CRLF" in e for e in res["global_errors"]))
            self.assertTrue(any("Header mismatch" in e for e in res["global_errors"]))
            self.assertTrue(any("Missing case_id" in e for e in res["global_errors"]))

            # Verify report writer produces one line per request even on bad CSV
            rep_md = tmp_dir / "eval.md"
            write_evaluation_report(res, rep_md, bad_csv)
            rep_text = rep_md.read_text(encoding="utf-8")
            self.assertIn("`case_35`", rep_text)
            self.assertEqual(EXPECTED_HEADER[0], "case_id")


if __name__ == "__main__":
    unittest.main()
