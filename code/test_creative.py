from copy import deepcopy
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.error import HTTPError

from creative_evidence import CreativeInspector, View, VisionProvider, local_frames
from creative_pilot import run_pilot
from evidence import DEFAULT_DATASET, retrieve_evidence
from main import FIELDS, output_row, write_plans
from planner import plan_campaign


def request_row(case_id, *, pilot=False):
    filename = "marketing_requests.csv" if pilot else "sample_marketing_requests.csv"
    with (DEFAULT_DATASET / filename).open(encoding="utf-8-sig", newline="") as stream:
        return next(row for row in csv.DictReader(stream) if row["case_id"] == case_id)


def allocation(plan):
    return {(a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"]
            for a in plan["allocations"]}


class CreativeTests(unittest.TestCase):
    def test_synthetic_paired_gate_only_changes_the_served_body_copy(self):
        request = request_row("case_455", pilot=True)
        original = retrieve_evidence(request)
        valid_copy = next(o["ad"]["ad_copy"] for o in original["options"] if o["ad"]["ad_id"] == "ad_217")
        base = plan_campaign(request, evidence=original)
        self.assertEqual(allocation(base), {("scope_1301", "ad_217"): 120})
        changed = deepcopy(original)
        better = next(o for o in changed["options"] if o["ad"]["ad_id"] == "ad_216")
        better["ad"]["ad_copy"] = valid_copy
        after = plan_campaign(request, evidence=changed)
        self.assertEqual(allocation(after), {("scope_1301", "ad_216"): 120})
        for field in ("primary", "secondary", "caps", "deliveries"):
            before_opt = next(o for o in original["options"] if o["ad"]["ad_id"] == "ad_216")
            self.assertEqual(before_opt[field], better[field])
        checks = [next(t["creative_clearance"] for t in p["trace"]["options"]
                       if t["ad_variant_id"] == "ad_216") for p in (base, after)]
        self.assertEqual([g["status"] for g in checks], ["verified_absent", "verified_present"])
        self.assertEqual(checks[1]["rule"]["source_id"], "ad-limit_921")
        self.assertEqual(checks[1]["observations"][0]["source_id"], "ad_216")
        # Synthetic control changes punctuation while leaving the required
        # body language, offer wording, CTA and asset untouched.
        better["ad"]["ad_copy"] += "!"
        control = plan_campaign(request, evidence=changed)
        self.assertEqual(allocation(control), allocation(after))

    def test_real_crop_is_verified_and_missing_review_cannot_approve(self):
        ready = plan_campaign(request_row("case_638", pilot=True))
        locked = plan_campaign(request_row("case_639", pilot=True))
        self.assertEqual(allocation(ready), {("scope_1453", "ad_71"): 150})
        self.assertEqual(locked["unallocated_budget_usd"], 150)
        asset_check = next(t["creative_clearance"] for t in ready["trace"]["options"]
                           if t["ad_variant_id"] == "ad_71")["observations"][1]
        self.assertEqual((asset_check["crop_top_pct"], asset_check["status"]), (76, "verified_absent"))
        unverified = plan_campaign(
            request_row("case_638", pilot=True), creative_inspector=CreativeInspector(DEFAULT_DATASET, reviews=None)
        )
        self.assertFalse(allocation(unverified))

    def test_pilot_served_window_caps_funding_even_when_longer_cut_is_cheaper(self):
        results = {p["kind"]: p for p in run_pilot()}
        self.assertEqual(len(results), 4)
        self.assertTrue(all(not p["invariant_errors"] and not p["model_usage"] for p in results.values()))
        video = results["served video duration"]
        chosen, = video["allocations"]
        self.assertEqual((chosen["ad_variant_id"], chosen["allocation_usd"]), ("ad_192", 130))
        gates = {c["ad"]: c["gate"] for c in video["clearance"]}
        short, long = gates["ad_192"]["observations"][0], gates["ad_193"]["observations"][0]
        self.assertEqual((short["served_window_ms"], short["timestamp_ms"]), ((0, 3900), 3500))
        self.assertEqual(long["served_window_ms"], (0, 10005))
        self.assertFalse(long["fits_slot_duration"])

    def test_future_edit_does_not_reallocate_and_keeps_evidence_in_output(self):
        request = request_row("case_01")
        plan = plan_campaign(request)
        without_test = plan_campaign(dict(request, question="Book supported Boston and Seattle placements."))
        self.assertEqual(allocation(plan), allocation(without_test))
        record = output_row(plan)
        proposals = [p for p in json.loads(record["comparisons_json"]) if p["status"] == "proposed"]
        self.assertEqual(len(proposals), 1)
        self.assertIn("Order ahead", proposals[0]["arms"][1])
        self.assertEqual(proposals[0]["secondary_limit"]["limit"], 10)
        rec, = json.loads(record["creative_recommendations_json"])
        source_ids = {e["source_id"] for e in json.loads(record["evidence_refs_json"])}
        self.assertTrue(set(rec["source_ids"]) <= source_ids)

    def test_synthetic_settled_zero_triggers_future_test_but_pending_does_not(self):
        request = dict(request_row("case_34"), question=(
            "Recommend a follow-up creative test for ad_13 only if the current cohort has a settled count of zero."
        ))
        evidence = retrieve_evidence(request)
        option = next(o for o in evidence["options"] if o["ad"]["ad_id"] == "ad_13")
        report = option["deliveries"][0]["qualifying_report"]
        report["count"] = 0
        verified = plan_campaign(request, evidence=evidence)
        self.assertTrue(verified["trace"]["creative_diagnostics"][0]["trigger_met"])
        self.assertEqual(len(verified["creative_recommendations"]), 1)
        report.update(count=None, settles_on="2026-06-16")
        pending = plan_campaign(request, evidence=evidence)
        self.assertFalse(pending["trace"]["creative_diagnostics"][0]["trigger_met"])
        self.assertEqual(pending["creative_recommendations"], [])

    def test_synthetic_explicit_market_commitments_precede_objective_rank(self):
        request = dict(request_row("case_16"), budget_usd="90",
                       question="Reserve at least $40 in Greater London and commit exactly $50 in West Midlands.")
        plan = plan_campaign(request)
        self.assertEqual(allocation(plan), {
            ("scope_93", "ad_69"): 30, ("scope_93", "ad_70"): 10, ("scope_121", "ad_70"): 50,
        })
        self.assertEqual(plan["unallocated_budget_usd"], 0)
        impossible = plan_campaign(dict(request, budget_usd="89"))
        self.assertEqual(impossible["allocations"], [])

    def test_synthetic_provider_cache_is_bound_to_render_model_and_asset(self):
        from PIL import Image

        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            assets = directory / "assets"
            assets.mkdir()
            asset = assets / "panel.png"
            Image.new("RGB", (16, 16), "red").save(asset)
            payloads = []

            def fixture(payload):
                payloads.append(payload)
                return {"model": "fixture-model-version", "usage": {"prompt_tokens": 12, "completion_tokens": 7},
                        "choices": [{"message": {"content": json.dumps({
                            "status": "verified_present", "observation": "fixture response", "value": "red",
                            "timestamp_ms": None,
                        })}}]}

            provider = VisionProvider("https://fixture.invalid/test", "fixture-model", "not-a-secret", send=fixture)
            inspector = CreativeInspector(assets, reviews=None, provider=provider, cache_dir=directory / "cache")
            self.assertFalse(inspector.observe(View("panel.png"), "accent")["cache_hit"])
            self.assertTrue(inspector.observe(View("panel.png"), "accent")["cache_hit"])
            self.assertFalse(inspector.observe(View("panel.png", 76), "accent")["cache_hit"])
            inspector.observe(View("panel.png"), "accent", modality="audio")
            self.assertEqual(len(payloads), 2)
            Image.new("RGB", (16, 16), "blue").save(asset)
            self.assertFalse(inspector.observe(View("panel.png"), "accent")["cache_hit"])
            provider.model = "different-fixture-model"
            self.assertFalse(inspector.observe(View("panel.png"), "accent")["cache_hit"])
            self.assertEqual(len(payloads), 4)
            self.assertTrue(all(r["method"] == "fixture provider" and r["input_tokens"] == 12
                                and r["output_tokens"] == 7 for r in provider.records))
            self.assertNotIn("not-a-secret", json.dumps(provider.records))

    def test_local_renderer_extracts_only_the_approved_image_crop(self):
        from PIL import Image

        asset = "media/amul/nashik-scooping-parlour-1931441694681199.jpg"
        _, data, mime = local_frames(DEFAULT_DATASET / asset, View(asset, 76))[0]
        with Image.open(io.BytesIO(data)) as render:
            self.assertEqual(render.size, (480, 456))
        self.assertEqual(mime, "image/png")

    def test_synthetic_provider_failure_is_redacted_and_not_cached(self):
        def fixture(payload):
            raise HTTPError("https://fixture.invalid/secret", 429, "secret response", None, None)

        provider = VisionProvider("https://fixture.invalid", "fixture-model", "fixture-token", send=fixture)
        inspector = CreativeInspector(DEFAULT_DATASET, reviews=None, provider=provider)
        view = View("media/amul/nashik-scooping-parlour-1931441694681199.jpg")
        for _ in range(2):
            self.assertEqual(inspector.observe(view, "uncertain cue")["status"], "could_not_verify")
        self.assertEqual([r["http_status"] for r in provider.records], [429, 429])
        self.assertNotIn("secret", json.dumps(provider.records))

    def test_normal_csv_and_trace_output(self):
        request = request_row("case_34")
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            requests, output, trace = (directory / name for name in ("input.csv", "output.csv", "trace.jsonl"))
            with requests.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, list(request))
                writer.writeheader()
                writer.writerow(request)
            write_plans(requests, output, trace_file=trace)
            with output.open(encoding="utf-8", newline="") as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(tuple(row), FIELDS)
            self.assertIn("pickup-time selector", row["creative_recommendations_json"])
            self.assertEqual(json.loads(trace.read_text(encoding="utf-8"))["unallocated_budget_usd"], 0)


if __name__ == "__main__":
    unittest.main()
