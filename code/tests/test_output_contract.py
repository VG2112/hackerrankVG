import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from main import CampaignAPI, HEADER, JSON_COLUMNS, serialize_output_row  # noqa: E402


class OutputContractTests(unittest.TestCase):
    def sample_row(self):
        return {
            "case_id": "case_example",
            "allocations_json": [{"ad_variant_id": "ad_example", "allocation_usd": 12.5}],
            "unallocated_budget_usd": 7.5,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "report_example", "detail": "metric evidence"}],
            "rationale": "Evidence supports a bounded allocation.",
        }

    def test_serialization_follows_exact_published_column_order(self):
        row = self.sample_row()
        cells = serialize_output_row(row)
        self.assertEqual(len(cells), 8)
        self.assertEqual(cells[0], row["case_id"])
        self.assertEqual(cells[1], json.dumps(row["allocations_json"], separators=(",", ":")))
        self.assertEqual(cells[2], "7.5")
        for index, column in enumerate(HEADER[3:-1], start=3):
            self.assertEqual(json.loads(cells[index]), row[column])
        self.assertEqual(cells[-1], row["rationale"])

    def test_csv_writer_preserves_eight_columns_and_json_arrays(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "output.csv"
            CampaignAPI._write_output(output, [self.sample_row()])
            with output.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, HEADER)
                rows = list(reader)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["case_id"], "case_example")
            self.assertEqual(float(rows[0]["unallocated_budget_usd"]), 7.5)
            for column in JSON_COLUMNS:
                parsed = json.loads(rows[0][column])
                self.assertIsInstance(parsed, list)
                self.assertTrue(all(isinstance(item, dict) for item in parsed))
            self.assertEqual(rows[0]["rationale"], self.sample_row()["rationale"])

    def test_contract_rejects_non_object_json_entries(self):
        row = self.sample_row()
        row["evidence_refs_json"] = ["not-an-object"]
        with self.assertRaises(TypeError):
            serialize_output_row(row)


if __name__ == "__main__":
    unittest.main()
