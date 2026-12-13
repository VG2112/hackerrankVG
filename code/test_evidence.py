import csv
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from evidence import DEFAULT_DATASET, retrieve_evidence


def case_row(filename, case_id):
    with (DEFAULT_DATASET / filename).open(encoding="utf-8-sig", newline="") as handle:
        return next(row for row in csv.DictReader(handle) if row["case_id"] == case_id)


def by_option(evidence):
    return {
        (option["scope"]["scope_id"], option["ad"]["ad_id"]): option
        for option in evidence["options"]
    }


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.starbucks = case_row("sample_marketing_requests.csv", "case_01")
        cls.ikea = case_row("sample_marketing_requests.csv", "case_02")

    def private_dataset(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        dataset = Path(folder.name)
        for path in DEFAULT_DATASET.glob("*.sqlite"):
            shutil.copy2(path, dataset / path.name)
        shutil.copytree(DEFAULT_DATASET / "campaign_briefs", dataset / "campaign_briefs")
        return dataset

    def edit_copy(self, dataset, database, statements):
        with closing(sqlite3.connect(dataset / f"{database}.sqlite")) as connection:
            for statement, params in statements:
                cursor = connection.execute(statement, params)
                self.assertEqual(cursor.rowcount, 1)
            connection.commit()

    def test_starbucks_baseline(self):
        evidence = retrieve_evidence(self.starbucks)
        self.assertIn("within 24 hours", evidence["brief"]["qualifying_outcome"])
        self.assertEqual(evidence["brief"]["source_id"], "campaign_briefs/starbucks.md")
        options = by_option(evidence)
        expected = (
            ("scope_110", "ad_13", "01", "02", "01", 72, 12, 3, 25, 70),
            ("scope_110", "ad_12", "02", "04", "02", 72, 8, 1, 25, 55),
            ("scope_29", "ad_13", "03", "06", "03", 90, 15, 1, 30, 110),
            ("scope_29", "ad_12", "04", "08", "04", 90, 9, None, 28, 110),
        )
        client_options = [o for o in options.values() if o["ad"]["ad_source"] == "campaign"]
        self.assertEqual(len(client_options), len(expected))
        for scope, ad, delivery, outcome, secondary, spend, orders, num, den, cap in expected:
            with self.subTest(scope=scope, ad=ad):
                option = options[scope, ad]
                primary, guardrail = option["primary"], option["secondary"]
                self.assertTrue(option["eligibility"]["eligible"])
                self.assertEqual(option["delivery_ids"], [f"delivery_{delivery}"])
                self.assertEqual(option["caps"]["max_spend_usd"], cap)
                self.assertEqual((primary["value"], primary["unit"], primary["status"]),
                                 (spend / orders, "USD", "confirmed"))
                self.assertEqual(primary["operands"], {
                    "spend_usd": spend, "qualifying_count": orders,
                    "event": self.starbucks["success_event"],
                })
                self.assertEqual(primary["source_ids"],
                                 [f"delivery_{delivery}", f"outcome-report_{outcome}"])
                self.assertEqual(guardrail["operands"],
                                 {"numerator": num, "denominator": den, "window_days": 7})
                self.assertEqual((guardrail["unit"], guardrail["operator"], guardrail["limit"]),
                                 ("percent", "<=", 10))
                self.assertEqual(guardrail["source_ids"], [f"secondary-report_{secondary}"])
                if num is None:
                    self.assertEqual((guardrail["value"], guardrail["status"],
                                      guardrail["meets_limit"]), (None, "pending", None))
                else:
                    self.assertEqual((guardrail["value"], guardrail["status"],
                                      guardrail["meets_limit"]),
                                     (100 * num / den, "confirmed", 100 * num <= 10 * den))

        peers = [o for o in options.values() if o["ad"]["ad_source"] == "peer"]
        self.assertTrue(peers)
        self.assertTrue(all(not o["eligibility"]["eligible"] for o in peers))
        boston = options["scope_110", "ad_12"]["caps"]
        self.assertEqual((boston["scope_max_spend_usd"], boston["ad_max_spend_usd"],
                          boston["remaining_capacity"]), (70, 55, 12))
        self.assertEqual((boston["ad_limit"]["limit_id"], boston["ad_limit"]["effective_on"],
                          boston["ad_limit"]["reported_on"]),
                         ("ad-limit_01", "2026-06-05", "2026-06-05"))
        self.assertEqual(boston["source_ids"], ["scope_110", "ad-limit_01"])
        video = options["scope_110", "ad_13"]["deliveries"][0]
        self.assertEqual(video["comparison_arms"][0]["arm_id"], "arm_01")
        self.assertEqual(video["comparison_arms"][0]["reported_on"], "2026-06-03")
        seattle = options["scope_29", "ad_13"]["deliveries"][0]
        self.assertIn("video-segment_02", {s["segment_report_id"] for s in seattle["video_segments"]})
        passing_caps = {
            key: option["caps"]["max_spend_usd"] for key, option in options.items()
            if option["eligibility"]["eligible"] and option["secondary"]["meets_limit"] is True
        }
        self.assertEqual(passing_caps, {("scope_110", "ad_12"): 55, ("scope_29", "ad_13"): 110})
        self.assertEqual(evidence["budget_usd"] - sum(passing_caps.values()), 15)

    def test_future_secondary_snapshot_cannot_change_june_5_evidence(self):
        dataset = self.private_dataset()
        before = retrieve_evidence(self.starbucks, dataset_dir=dataset)
        self.edit_copy(dataset, "secondary_reports", [
            ("UPDATE secondary_reports SET numerator = 28 "
             "WHERE report_id = ? AND reported_on = '2026-06-08' AND numerator = 0",
             ("secondary-report_05",)),
        ])
        after = retrieve_evidence(self.starbucks, dataset_dir=dataset)
        # Whole-response equality covers every option and its eligibility,
        # caps, operands, values, statuses, source IDs and dated report rows.
        self.assertEqual(before, after)
        self.assertNotIn("secondary-report_05", json.dumps(after))
        pending = by_option(after)["scope_29", "ad_12"]["deliveries"][0]["secondary_reports"][0]
        self.assertEqual((pending["report_id"], pending["reported_on"], pending["settles_on"],
                          pending["numerator"], pending["denominator"]),
                         ("secondary-report_04", "2026-06-05", "2026-06-08", None, 28))
        on_june_8 = retrieve_evidence(dict(self.starbucks, as_of="2026-06-08"), dataset_dir=dataset)
        visible = by_option(on_june_8)["scope_29", "ad_12"]["secondary"]
        self.assertEqual((visible["value"], visible["status"], visible["source_ids"]),
                         (100, "confirmed", ["secondary-report_05"]))

    def test_ikea_scope_and_worked_comparison(self):
        evidence = retrieve_evidence(self.ikea)
        self.assertIn("fulfillment log", evidence["brief"]["qualifying_outcome"])
        options = by_option(evidence)
        chicago = options["scope_35", "ad_03"]
        self.assertEqual((chicago["scope"]["region"], chicago["scope"]["age_band"],
                          chicago["scope"]["eligible"]), ("Chicago", "18\u201324", 0))
        self.assertFalse(chicago["eligibility"]["eligible"])
        self.assertIn("scope_35", chicago["eligibility"]["source_ids"])
        self.assertEqual(chicago["primary"]["operands"]["qualifying_count"], 30)
        self.assertEqual(chicago["primary"]["value"], 63 / 30)
        self.assertEqual(chicago["primary"]["source_ids"], ["delivery_20", "outcome-report_40"])
        self.assertEqual(chicago["secondary"]["source_ids"], ["secondary-report_23"])
        self.assertFalse(chicago["secondary"]["meets_limit"])

        db_uri = (DEFAULT_DATASET / "delivery_report.sqlite").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(db_uri, uri=True)) as db:
            scopes_uri = (DEFAULT_DATASET / "case_scopes.sqlite").as_uri() + "?mode=ro"
            db.execute("ATTACH DATABASE ? AS scopes", (scopes_uri,))
            wrong, = db.execute("""
                SELECT approval.scope_id, approval.age_band, approval.eligible
                FROM delivery_report d
                JOIN case_scopes actual ON actual.scope_id = d.scope_id
                JOIN case_scopes approval ON approval.case_id = actual.case_id
                    AND approval.region = actual.region AND approval.eligible = 1
                WHERE d.delivery_id = ?
            """, ("delivery_20",)).fetchall()
        self.assertEqual(wrong, ("scope_40", "18+", 1))
        self.assertEqual(options["scope_40", "ad_03"]["primary"]["operands"]["qualifying_count"], 10)

        # Derive the choices from evidence first, then read the official row.
        chosen = {}
        for scope in ("scope_54", "scope_40"):
            winner = min(
                (o for (scope_id, _), o in options.items()
                 if scope_id == scope and o["eligibility"]["eligible"]
                 and o["secondary"]["meets_limit"] is True),
                key=lambda o: o["primary"]["value"],
            )
            chosen[(scope, winner["ad"]["ad_id"])] = winner["caps"]["max_spend_usd"]
        self.assertEqual(chosen, {("scope_54", "ad_05"): 77, ("scope_40", "ad_04"): 77})
        self.assertEqual(evidence["budget_usd"] - sum(chosen.values()), 17)

        official = case_row("sample_output.csv", "case_02")
        self.assertEqual(chosen, {
            (a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"]
            for a in json.loads(official["allocations_json"])
        })
        self.assertEqual(evidence["budget_usd"] - sum(chosen.values()),
                         float(official["unallocated_budget_usd"]))
        for metric in json.loads(official["decision_metrics_json"]):
            actual = options[metric["scope"]["scope_id"], metric["ad_variant_id"]]
            for field in ("primary", "secondary"):
                value = actual[field]["value"]
                actual_metric = {k: actual[field][k] for k in metric[field]}
                if value is not None:
                    actual_metric["value"] = round(value, 2)
                self.assertEqual(actual_metric, metric[field])
            self.assertEqual(actual["primary"]["operands"]["qualifying_count"],
                             metric["qualifying_outcomes"])
            self.assertEqual(actual["primary"]["operands"]["spend_usd"], metric["spend_usd"])

    def test_synthetic_two_visible_snapshots_do_not_multiply_cohort(self):
        dataset = self.private_dataset()
        self.edit_copy(dataset, "outcome_reports", [
            ("INSERT INTO outcome_reports VALUES (?, ?, ?, 'outcome', 6, '2026-06-04', NULL, NULL)",
             ("synthetic-outcome", "delivery_02", self.starbucks["success_event"])),
        ])
        self.edit_copy(dataset, "secondary_reports", [
            ("INSERT INTO secondary_reports VALUES (?, ?, ?, 2, 25, 7, '2026-06-04', NULL)",
             ("synthetic-secondary", "delivery_02", self.starbucks["secondary_metric"])),
        ])
        evidence = retrieve_evidence(self.starbucks, dataset_dir=dataset)
        option = by_option(evidence)["scope_110", "ad_12"]
        self.assertEqual(option["delivery_ids"], ["delivery_02"])
        self.assertEqual(option["primary"]["operands"]["spend_usd"], 72)
        self.assertEqual(option["primary"]["operands"]["qualifying_count"], 6)
        self.assertEqual(option["primary"]["value"], 12)
        self.assertEqual(option["secondary"]["value"], 8)
        self.assertEqual(option["primary"]["source_ids"], ["delivery_02", "synthetic-outcome"])
        self.assertEqual(option["secondary"]["source_ids"], ["synthetic-secondary"])
        self.assertNotIn("outcome-report_04", option["source_ids"])
        self.assertNotIn("secondary-report_02", option["source_ids"])

    def test_synthetic_zero_is_distinct_from_unavailable(self):
        dataset = self.private_dataset()
        self.edit_copy(dataset, "outcome_reports", [
            ("UPDATE outcome_reports SET count = 0 WHERE report_id = ?", ("outcome-report_04",)),
        ])
        self.edit_copy(dataset, "secondary_reports", [
            ("UPDATE secondary_reports SET numerator = 0 WHERE report_id = ?", ("secondary-report_02",)),
            ("UPDATE secondary_reports SET numerator = 0, denominator = 0 WHERE report_id = ?",
             ("secondary-report_01",)),
            ("DELETE FROM secondary_reports WHERE report_id = ?", ("secondary-report_03",)),
        ])
        evidence = retrieve_evidence(self.starbucks, dataset_dir=dataset)
        options = by_option(evidence)
        zero = options["scope_110", "ad_12"]
        self.assertEqual(zero["primary"]["operands"]["qualifying_count"], 0)
        self.assertEqual((zero["primary"]["value"], zero["primary"]["status"]), (None, "unavailable"))
        self.assertEqual((zero["secondary"]["value"], zero["secondary"]["status"],
                          zero["secondary"]["meets_limit"]), (0, "confirmed", True))
        empty_window = options["scope_110", "ad_13"]["secondary"]
        self.assertEqual(empty_window["operands"]["denominator"], 0)
        self.assertEqual((empty_window["value"], empty_window["status"], empty_window["meets_limit"]),
                         (None, "unavailable", None))
        missing = options["scope_29", "ad_13"]["secondary"]
        self.assertEqual(missing["operands"]["denominator"], None)
        self.assertEqual((missing["value"], missing["status"], missing["source_ids"]),
                         (None, "unavailable", []))
        maximize = dict(self.starbucks, objective="max_confirmed_outcomes")
        count = by_option(retrieve_evidence(maximize, dataset_dir=dataset))["scope_110", "ad_12"]["primary"]
        self.assertEqual((count["value"], count["unit"], count["status"]), (0, "count", "confirmed"))

    def test_synthetic_cap_requires_both_publication_and_effective_dates(self):
        dataset = self.private_dataset()
        self.edit_copy(dataset, "ad_limits", [
            ("INSERT INTO ad_limits VALUES (?, 'scope_110', 'ad_12', ?, NULL, ?, ?, 'Synthetic fixture')",
             ("synthetic-prior", 65, "2026-06-04", "2026-06-04")),
            ("INSERT INTO ad_limits VALUES (?, 'scope_110', 'ad_12', ?, NULL, ?, ?, 'Synthetic fixture')",
             ("synthetic-not-effective", 0, "2026-06-06", "2026-06-05")),
            ("INSERT INTO ad_limits VALUES (?, 'scope_110', 'ad_12', ?, NULL, ?, ?, 'Synthetic fixture')",
             ("synthetic-not-published", 2, "2026-06-05", "2026-06-06")),
        ])
        evidence = retrieve_evidence(self.starbucks, dataset_dir=dataset)
        caps = by_option(evidence)["scope_110", "ad_12"]["caps"]
        self.assertEqual((caps["max_spend_usd"], caps["ad_limit"]["limit_id"]), (55, "ad-limit_01"))
        later = retrieve_evidence(dict(self.starbucks, as_of="2026-06-06"), dataset_dir=dataset)
        caps = by_option(later)["scope_110", "ad_12"]["caps"]
        self.assertEqual((caps["max_spend_usd"], caps["ad_limit"]["limit_id"]),
                         (0, "synthetic-not-effective"))

    def test_synthetic_conflicting_definition_requires_review(self):
        dataset = self.private_dataset()
        self.edit_copy(dataset, "outcome_reports", [
            ("UPDATE outcome_reports SET measurement_definition = ? WHERE report_id = ?",
             ("Unique new customers with a fulfilled first app order.", "outcome-report_04")),
            ("INSERT INTO outcome_reports VALUES (?, ?, ?, 'outcome', 30, '2026-06-04', NULL, ?)",
             ("synthetic-different-definition", "delivery_02", self.starbucks["success_event"],
              "App order attempts, including unfulfilled and repeat orders.")),
        ])
        evidence = retrieve_evidence(self.starbucks, dataset_dir=dataset)
        option = by_option(evidence)["scope_110", "ad_12"]
        self.assertEqual((option["primary"]["status"], option["primary"]["value"]), ("unavailable", None))
        self.assertEqual(set(option["primary"]["source_ids"]),
                         {"delivery_02", "outcome-report_04", "synthetic-different-definition"})
        self.assertIsNone(option["deliveries"][0]["qualifying_report"])


if __name__ == "__main__":
    unittest.main()
