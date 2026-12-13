"""Regression checks for binding rules first encountered in the scored inputs."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from creative_evidence import ABSENT, PRESENT, UNKNOWN, CreativeInspector, View, sha256_file
from evidence import DEFAULT_DATASET, retrieve_evidence
from planner import plan_campaign


def request_for(case_id):
    with (DEFAULT_DATASET / "marketing_requests.csv").open(encoding="utf-8-sig", newline="") as stream:
        return next(r for r in csv.DictReader(stream) if r["case_id"] == case_id)


class FullRunRuleTests(unittest.TestCase):
    def test_served_windows_from_one_master_authorize_different_samsung_placements(self):
        teaser = plan_campaign(request_for("case_216"))
        demo = plan_campaign(request_for("case_456"))
        for plan, expected, window, cue in (
            (teaser, "ad_195", (0, 5200), "SAMSUNG presents"),
            (demo, "ad_194", (7800, 12000), "Quick Share"),
        ):
            self.assertEqual([(a["ad_variant_id"], a["allocation_usd"]) for a in plan["allocations"]],
                             [(expected, 160)])
            gates = [o["creative_clearance"] for o in plan["trace"]["options"] if o["creative_clearance"]]
            self.assertEqual({g["status"] for g in gates}, {PRESENT, ABSENT})
            observation = next(g["observations"][0] for g in gates if g["status"] == PRESENT)
            self.assertEqual(observation["delivered_window_ms"], window)
            self.assertTrue(observation["window_source_ids"])
            self.assertIn(cue, observation["value"])
            self.assertTrue(window[0] <= observation["timestamp_ms"] < window[1])
            proposed = next(c for c in plan["comparisons"] if c["status"] == "proposed")
            self.assertEqual(proposed["rollout_budget_effect_usd"], 0)
            self.assertEqual(proposed["ad_variant_id"], expected)

    def test_synthetic_single_frame_cannot_prove_absence_or_approve_another_render(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "fixture.mp4"
            path.write_bytes(b"synthetic identity only, no video stream")
            manifest = root / "review.json"
            review = {"asset_path": path.name, "sha256": sha256_file(path), "feature": "opening cue",
                      "crop_top_pct": 100, "modality": "visual", "timestamp_ms": 500,
                      "placement_window_ms": [0, 1000], "status": ABSENT,
                      "observation": "One reviewed frame", "method": "Synthetic review"}
            view = View(path.name, window_ms=(0, 1000))
            manifest.write_text(json.dumps([review]), encoding="utf-8")
            self.assertEqual(CreativeInspector(root, reviews=manifest).observe(view, "opening cue")["status"],
                             UNKNOWN)
            review.update(status=PRESENT)
            manifest.write_text(json.dumps([review]), encoding="utf-8")
            inspector = CreativeInspector(root, reviews=manifest)
            self.assertEqual(inspector.observe(view, "opening cue")["status"], PRESENT)
            self.assertEqual(inspector.observe(View(path.name, window_ms=(0, 1200)), "opening cue")["status"],
                             UNKNOWN)

    def test_reconciled_returns_and_unresolved_publication_use_different_pooling_results(self):
        plan = plan_campaign(request_for("case_161"))
        arm = plan["comparisons"][0]["arm_results"][1]
        self.assertEqual(arm["primary"]["operands"]["qualifying_count"], 113)
        self.assertEqual(arm["primary"]["operands"]["spend_usd"], 638.85)
        self.assertIn("outcome-report_5217", arm["primary"]["source_ids"])
        self.assertEqual((arm["secondary"]["operands"]["numerator"],
                          arm["secondary"]["operands"]["denominator"]), (57, 545))
        self.assertIs(arm["secondary"]["meets_limit"], False)
        self.assertEqual(plan["allocations"][0]["ad_variant_id"], "ad_92")
        unsettled = plan_campaign(request_for("case_58"))["comparisons"][0]["arm_results"][1]
        self.assertEqual(unsettled["primary"]["status"], "pending")
        self.assertIn("outcome-report_5213", unsettled["primary"]["source_ids"])
        self.assertIn("migrated drafts", unsettled["secondary"]["reason"])
        self.assertEqual(len(unsettled["individual_delivery_results"]), 2)

    def test_peer_inspiration_keeps_unrelated_numeric_reference_separate(self):
        plan = plan_campaign(request_for("case_190"))
        idea = plan["creative_recommendations"][0]
        self.assertEqual(idea["observation"]["source_id"], "ad_105")
        self.assertIn("TRIPLE MINT JOY", idea["reference"])
        self.assertNotIn("delivery_2071", idea["source_ids"])
        self.assertEqual(plan["trace"]["reference_reviews"][0]["status"], "different_outcome")

    def test_served_metadata_missing_blocks_clearance_but_allows_conditional_design(self):
        plan = plan_campaign(request_for("case_304"))
        self.assertEqual(plan["unallocated_budget_usd"], 155)
        gate = next(o["creative_clearance"] for o in plan["trace"]["options"] if o["ad_variant_id"] == "ad_124")
        self.assertEqual(gate["status"], UNKNOWN)
        proposed = next(c for c in plan["comparisons"] if c["status"] == "proposed")
        self.assertIn("Confirm a compliant control", proposed["launch_condition"])
        self.assertEqual(proposed["rollout_budget_effect_usd"], 0)

    def test_live_mode_review_is_a_separate_binding_audit(self):
        request = request_for("case_382")
        evidence = retrieve_evidence(request)
        self.assertEqual(plan_campaign(request, evidence=evidence)["allocations"][0]["ad_variant_id"], "ad_107")
        option = next(o for o in evidence["options"] if o["ad"]["ad_id"] == "ad_107"
                      and o["eligibility"]["eligible"])
        report = next(r for r in option["deliveries"][0]["secondary_reports"]
                      if r["metric"] == "live_mode_misrouting_rate")
        report["numerator"] = 1
        failed = plan_campaign(request, evidence=evidence)
        self.assertEqual(failed["allocations"], [])
        report.update(numerator=None, settles_on="2099-01-01")
        pending = plan_campaign(request, evidence=evidence)
        check = next(t["additional_checks"][0] for t in pending["trace"]["options"]
                     if t["ad_variant_id"] == "ad_107" and t["eligibility"]["eligible"])
        self.assertEqual((check["status"], check["meets_limit"]), ("pending", None))

    def test_single_card_and_gallery_requirements_have_different_bookings(self):
        card = plan_campaign(request_for("case_188"))
        gallery = plan_campaign(request_for("case_303"))
        self.assertEqual([(r["ad_variant_id"], r["allocation_usd"]) for r in card["allocations"]],
                         [("ad_34", 118)])
        self.assertEqual([(r["ad_variant_id"], r["allocation_usd"]) for r in gallery["allocations"]],
                         [("ad_33", 150)])
        self.assertEqual(card["unallocated_budget_usd"], 32)

    def test_test_slot_needs_timing_and_independent_roster(self):
        feasible = plan_campaign(request_for("case_433"))
        short = plan_campaign(request_for("case_459"))
        self.assertEqual(feasible["test_feasibility"]["selected_slot"], "Accelerated")
        self.assertEqual(feasible["test_feasibility"]["result_on"], "2026-02-25")
        self.assertIsNone(short["test_feasibility"]["selected_slot"])
        self.assertEqual(short["unallocated_budget_usd"], 30)
        self.assertEqual([(s["fits_deadline"], s["fits_audience"])
                          for s in short["test_feasibility"]["slot_options"]], [(False, True), (False, False)])

    def test_priced_crop_proposal_keeps_the_signed_market(self):
        request = request_for("case_446")
        plan = plan_campaign(request)
        proposal = next(c for c in plan["comparisons"] if c["status"] == "proposed")
        self.assertEqual(plan["unallocated_budget_usd"], 54)
        self.assertIs(proposal["fits_budget"], True)
        evidence = retrieve_evidence(request)
        region = next(o["scope"]["region"] for o in evidence["options"]
                      if o["scope"]["scope_id"] == proposal["scope_id"])
        self.assertEqual(region, "Los Angeles")


if __name__ == "__main__":
    unittest.main()
