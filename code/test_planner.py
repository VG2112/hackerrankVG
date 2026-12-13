import csv
from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from evidence import DEFAULT_DATASET, retrieve_evidence
from planner import _bounds, _measures, plan_campaign
from request_terms import audit_bounds


def sample(case_id, filename="sample_marketing_requests.csv"):
    with (DEFAULT_DATASET / filename).open(encoding="utf-8-sig", newline="") as handle:
        return next(row for row in csv.DictReader(handle) if row["case_id"] == case_id)


def keyed(rows):
    return {(row["scope"]["scope_id"], row["ad_variant_id"]): row for row in rows}


class PlannerTests(unittest.TestCase):
    def _synthetic_dataset(self, database, sql, params):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name)
        for original in DEFAULT_DATASET.glob("*.sqlite"):
            shutil.copy2(original, path / original.name)
        shutil.copytree(DEFAULT_DATASET / "campaign_briefs", path / "campaign_briefs")
        with closing(sqlite3.connect(path / f"{database}.sqlite")) as db:
            db.executemany(sql, params)
            db.commit()
        return path

    def test_starbucks_and_ikea_rollout(self):
        for case_id, allocations, balance in (
            ("case_01", {("scope_110", "ad_12"): 55, ("scope_29", "ad_13"): 110}, 15),
            ("case_02", {("scope_54", "ad_05"): 77, ("scope_40", "ad_04"): 77}, 17),
        ):
            with self.subTest(case_id=case_id):
                plan = plan_campaign(sample(case_id))
                self.assertEqual({key: a["allocation_usd"] for key, a in keyed(plan["allocations"]).items()},
                                 allocations)
                self.assertEqual(plan["unallocated_budget_usd"], balance)
        trace = keyed(plan["trace"]["options"])["scope_35", "ad_03"]
        self.assertFalse(trace["eligibility"]["eligible"])
        self.assertIn("outcome-report_40", trace["source_ids"])

    def test_shared_scope_cap_in_real_red_bull_case(self):
        plan = plan_campaign(sample("case_16"))
        self.assertEqual([(a["scope"]["scope_id"], a["ad_variant_id"], a["allocation_usd"])
                          for a in plan["allocations"]],
                         [("scope_93", "ad_69", 30), ("scope_121", "ad_70", 89), ("scope_93", "ad_70", 45)])
        traces = keyed(plan["trace"]["options"])
        self.assertEqual(traces["scope_93", "ad_69"]["binding_limits"], ["ad_cap"])
        self.assertEqual(traces["scope_93", "ad_70"]["scope_room_before_usd"], 45)
        self.assertEqual(traces["scope_93", "ad_70"]["remaining_scope_usd"], 0)
        self.assertEqual(plan["unallocated_budget_usd"], 36)

    def test_exact_secondary_floor_passes(self):
        plan = plan_campaign(sample("case_25"))
        key = "scope_94", "ad_113"
        metric = keyed(plan["decision_metrics"])[key]["secondary"]
        self.assertEqual(metric["operands"]["numerator"], 47)
        self.assertEqual(metric["operands"]["denominator"], 50)
        self.assertEqual(metric["value"], 94)
        self.assertIs(metric["meets_limit"], True)
        self.assertEqual(keyed(plan["allocations"])[key]["allocation_usd"], 65)

    def test_synthetic_rounded_rate_cannot_pass_exact_guardrail(self):
        dataset = self._synthetic_dataset(
            "secondary_reports",
            "UPDATE secondary_reports SET numerator=?, denominator=? WHERE delivery_id=?",
            [(93996, 100000, "delivery_414")],
        )
        plan = plan_campaign(sample("case_25"), dataset_dir=dataset)
        key = "scope_94", "ad_113"
        metric = keyed(plan["decision_metrics"])[key]["secondary"]
        self.assertEqual(round(metric["value"], 2), 94.00)
        self.assertLess(metric["value"], 94)
        self.assertIs(metric["meets_limit"], False)
        self.assertNotIn(key, keyed(plan["allocations"]))

    def test_sample_net_value_prioritizes_contribution_per_dollar(self):
        plan = plan_campaign(sample("case_12"))
        self.assertEqual([(a["scope"]["scope_id"], a["allocation_usd"]) for a in plan["allocations"]],
                         [("scope_101", 75), ("scope_46", 50)])
        metrics = keyed(plan["decision_metrics"])
        midwest = metrics["scope_101", "ad_53"]["primary"]
        northeast = metrics["scope_46", "ad_53"]["primary"]
        self.assertEqual((midwest["value"], northeast["value"]), (15 * 26 - 61, 16 * 26 - 73))
        self.assertGreater(midwest["net_per_spend_usd"], northeast["net_per_spend_usd"])
        self.assertEqual(midwest["net_change_if_one_outcome_reversed_usd"], -26)

    def test_synthetic_indivisible_signed_quote_projects_whole_outcomes(self):
        dataset = self._synthetic_dataset(
            "ad_limits", "INSERT INTO ad_limits VALUES (?, ?, 'ad_53', ?, NULL, ?, ?, ?)",
            [(f"synthetic-{scope}", scope, price, "2026-12-15", "2026-12-15",
              "Signed indivisible booking for the next flight.")
             for scope, price in (("scope_101", 30), ("scope_46", 80))],
        )
        request = dict(sample("case_12"), objective="max_confirmed_outcomes",
                       question="Book at most one complete block at its signed amount.")
        plan = plan_campaign(request, dataset_dir=dataset)
        self.assertEqual([(a["scope"]["scope_id"], a["allocation_usd"]) for a in plan["allocations"]],
                         [("scope_46", 80)])
        traces = keyed(plan["trace"]["options"])
        self.assertEqual(traces["scope_101", "ad_53"]["projection"]["qualifying_count"], 7)
        self.assertEqual(traces["scope_46", "ad_53"]["projection"]["qualifying_count"], 17)
        self.assertEqual(plan["unallocated_budget_usd"], 45)

    def test_assignment_audit_allows_only_proven_pooling(self):
        # Inspect raw scored-case evidence and arithmetic only; do not run a scored plan.
        for case_id, ids, expected in (
            ("case_107", ("delivery_574", "delivery_575"), (168, 80, 936)),
            ("case_52", ("delivery_622", "delivery_623"), None),
        ):
            with self.subTest(case_id=case_id):
                request = sample(case_id, "marketing_requests.csv")
                evidence = retrieve_evidence(request)
                deliveries = [d for o in evidence["options"] for d in o["deliveries"] if d["delivery_id"] in ids]
                primary, secondary, proof = _measures(request, deliveries)
                if expected is None:
                    self.assertIsNone(proof)
                    self.assertEqual((primary["status"], secondary["status"]), ("unavailable", "unavailable"))
                else:
                    self.assertEqual(proof["arm_id"], "arm_02")
                    self.assertEqual((primary["operands"]["qualifying_count"],
                                      secondary["operands"]["numerator"],
                                      secondary["operands"]["denominator"]), expected)
                    self.assertAlmostEqual(primary["value"], 582.48 / 168)

    def test_fixed_cohort_uncertainty_uses_worst_case(self):
        # Check policy arithmetic against the supplied audit, without scored plans.
        for case_id, counted, result in (("case_642", 0, True), ("case_643", 1, False)):
            with self.subTest(case_id=case_id):
                request = sample(case_id, "marketing_requests.csv")
                evidence = retrieve_evidence(request)
                option, = [o for o in evidence["options"] if o["secondary"]["status"] == "pending"]
                guardrail = option["secondary"]
                self.assertTrue(_bounds(request, option, guardrail, audit_bounds(request["question"])))
                self.assertEqual(guardrail["status"], "partial_window")
                self.assertEqual(guardrail["bounds"]["best_case_pct"], counted)
                self.assertEqual(guardrail["bounds"]["worst_case_pct"], counted + 2)
                self.assertIs(guardrail["meets_limit"], result)

    def test_price_check_keeps_test_outside_rollout(self):
        for case_id, left, fits in (("case_636", 60, True), ("case_637", 30, False)):
            with self.subTest(case_id=case_id):
                plan = plan_campaign(sample(case_id))
                test = plan["test_feasibility"]
                self.assertEqual((test["estimated_cost_usd"], test["available_for_test_usd"],
                                  test["fits_budget"]), (50, left, fits))
                self.assertEqual(plan["unallocated_budget_usd"], left)

    def test_synthetic_signed_test_quote_includes_setup_delivery_and_review(self):
        quote = ("Signed rollout clearance. The separate test slot is November 23. "
                 "The media floor is $25 for each arm and the setup is $6 once. "
                 "Each arm must book 15 distinct eligible recipients, with 34 available per arm "
                 "and 18 assigned per arm per day. Allow two days after delivery for reports.")
        dataset = self._synthetic_dataset(
            "ad_limits", "UPDATE ad_limits SET reason=? WHERE scope_id=? AND ad_id=?",
            [(quote, "scope_327", "ad_139")],
        )
        request = sample("case_636")
        request["question"] += " Provide a result by November 25."
        plan = plan_campaign(request, dataset_dir=dataset)
        test = plan["test_feasibility"]
        self.assertEqual(test["estimated_cost_usd"], 56)
        self.assertTrue(test["fits_budget"])
        self.assertEqual((test["delivery_days"], test["reporting_days"], test["result_on"]),
                         (1, 2, "2026-11-26"))
        self.assertFalse(test["fits_deadline"])
        self.assertEqual(plan["unallocated_budget_usd"], 60)

    def test_synthetic_portfolio_respects_overlap_and_market_limit(self):
        question = (
            "The signed media plan offers three fixed booking options. "
            "Seattle video: spend $60 on ad_13 in Seattle for 12 qualifying orders "
            "from 20 installs with 3 expected uninstalls. "
            "Boston text: spend $50 on ad_12 in Boston for 8 qualifying orders "
            "from 20 installs with 1 expected uninstall. "
            "Two-market bundle: spend $42 on Seattle ad_13 for 10 qualifying orders "
            "and $48 on Boston ad_12 for 7. "
            "The bundle projects 1 uninstall from 12 Seattle installs and 1 from 18 Boston installs. "
            "Buy each option at most once. The bundle overlaps both standalone buys."
        )
        request = dict(sample("case_01"), question=question, budget_usd="120",
                       objective="max_confirmed_outcomes")
        account_plan = plan_campaign(request)
        self.assertEqual({k: a["allocation_usd"] for k, a in keyed(account_plan["allocations"]).items()},
                         {("scope_29", "ad_13"): 60, ("scope_110", "ad_12"): 50})
        bounded = dict(request, question=question + " There is also a 12% uninstall cap in every funded market.")
        market_plan = plan_campaign(bounded)
        self.assertEqual({k: a["allocation_usd"] for k, a in keyed(market_plan["allocations"]).items()},
                         {("scope_29", "ad_13"): 42, ("scope_110", "ad_12"): 48})
        self.assertEqual(market_plan["unallocated_budget_usd"], 30)
        self.assertEqual(market_plan["trace"]["signed_portfolio"]["selected_packages"], ("Two-market bundle",))


if __name__ == "__main__":
    unittest.main()
