#!/usr/bin/env python3
"""Leakage test: remove/shuffle data after as_of, re-run, assert output identical."""
import sys
sys.path.insert(0, '.')

import sqlite3
import json
import tempfile
import shutil
from pathlib import Path

# Load original data
from code.data.loader import (
    get_deliveries_for_scopes,
    get_outcome_reports_for_deliveries,
    get_secondary_reports_for_deliveries,
    get_ab_tests_for_deliveries,
    get_scopes_for_case,
    get_case_request,
)
from code.agent.engine import compute_performance, allocate_budget, build_decision_metrics, get_ab_test_findings, propose_creative_tests, generate_creative_recommendations, collect_evidence_refs, build_rationale

def run_case(case_id: str, data_dir: Path) -> dict:
    """Run a single case using the given data directory."""
    request_data = get_case_request(case_id)
    if not request_data:
        return {}

    # Override DATA_DIR
    import code.data.loader as loader
    original_data_dir = loader.DATA_DIR
    loader.DATA_DIR = data_dir

    try:
        performances = compute_performance(
            case_id=case_id,
            as_of=request_data["as_of"],
            objective=request_data["objective"],
            success_event=request_data["success_event"],
            secondary_metric=request_data["secondary_metric"],
            secondary_operator=request_data["secondary_operator"],
            secondary_limit_pct=float(request_data["secondary_limit_pct"]),
            outcome_value_usd=float(request_data["outcome_value_usd"]) if request_data["outcome_value_usd"] else None,
            incentive_cost_usd=float(request_data["incentive_cost_usd"]) if request_data["incentive_cost_usd"] else None,
        )

        allocations, unallocated = allocate_budget(performances, float(request_data["budget_usd"]), request_data["objective"])
        decision_metrics = build_decision_metrics(performances, allocations)
        comparisons = get_ab_test_findings(case_id, request_data["as_of"])
        proposed_tests = propose_creative_tests(case_id, performances, request_data["as_of"])
        comparisons.extend(proposed_tests)
        creative_recs = generate_creative_recommendations(case_id, performances, allocations, request_data["as_of"])
        evidence_refs = collect_evidence_refs(case_id, performances, allocations, request_data["as_of"])
        rationale = build_rationale(case_id, performances, allocations, unallocated, float(request_data["budget_usd"]), request_data["objective"], request_data["secondary_metric"], float(request_data["secondary_limit_pct"]), request_data["secondary_operator"])

        return {
            "allocations": [a.model_dump() for a in allocations],
            "unallocated_budget_usd": unallocated,
            "decision_metrics": [dm.model_dump() for dm in decision_metrics],
            "creative_recommendations": [cr.model_dump() for cr in creative_recs],
            "comparisons": [c.model_dump() for c in comparisons],
            "evidence_refs": [er.model_dump() for er in evidence_refs],
            "rationale": rationale,
        }
    finally:
        loader.DATA_DIR = original_data_dir

def create_filtered_data(original_db: Path, filtered_db: Path, as_of: str):
    """Create a filtered database with only rows where date <= as_of."""
    conn_orig = sqlite3.connect(original_db)
    conn_filt = sqlite3.connect(filtered_db)
    conn_filt.row_factory = sqlite3.Row
    conn_orig.row_factory = sqlite3.Row

    # Copy all tables but filter by date
    tables_to_filter = {
        'delivery_report': 'delivery_date',
        'outcome_reports': 'reported_on',
        'secondary_reports': 'reported_on',
        'ab_tests': 'reported_on',
        'video_segment_metrics': 'reported_on',
        'ad_limits': 'effective_on',
    }

    for table, date_col in tables_to_filter.items():
        # Get schema
        cursor = conn_orig.execute(f"SELECT sql FROM sqlite_master WHERE type='table' AND name='{table}'")
        row = cursor.fetchone()
        if row:
            schema = row[0]
            conn_filt.execute(schema)

        # Copy filtered data
        cursor = conn_orig.execute(f"SELECT * FROM {table} WHERE {date_col} <= ?", (as_of,))
        rows = cursor.fetchall()
        if rows:
            placeholders = ','.join('?' * len(rows[0]))
            conn_filt.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)

    # Copy unfiltered tables
    for table in ['case_scopes', 'ads']:
        cursor = conn_orig.execute(f"SELECT sql FROM sqlite_master WHERE type='table' AND name='{table}'")
        row = cursor.fetchone()
        if row:
            schema = row[0]
            conn_filt.execute(schema)
        cursor = conn_orig.execute(f"SELECT * FROM {table}")
        rows = cursor.fetchall()
        if rows:
            placeholders = ','.join('?' * len(rows[0]))
            conn_filt.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)

    conn_filt.commit()
    conn_orig.close()
    conn_filt.close()

def test_leakage():
    """Test that output doesn't change when filtering out data after as_of."""
    test_cases = ['case_01', 'case_05', 'case_10', 'case_16', 'case_26']

    all_passed = True
    for case_id in test_cases:
        print(f"Testing leakage for {case_id}...")

        request_data = get_case_request(case_id)
        if not request_data:
            print(f"  SKIP: {case_id} not found")
            continue

        as_of = request_data["as_of"]

        # Run with original data
        original_output = run_case(case_id, Path("dataset"))

        # Create filtered data directory
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            filtered_db_dir = tmpdir
            filtered_db_dir.mkdir(exist_ok=True)

            # Filter each database
            for db_name in ['delivery_report.sqlite', 'outcome_reports.sqlite', 'secondary_reports.sqlite', 'ab_tests.sqlite', 'video_segment_metrics.sqlite', 'ad_limits.sqlite']:
                create_filtered_data(
                    Path("dataset") / db_name,
                    filtered_db_dir / db_name,
                    as_of
                )

            # Copy unfiltered tables
            for db_name in ['case_scopes.sqlite', 'ads.sqlite']:
                shutil.copy2(Path("dataset") / db_name, filtered_db_dir / db_name)

            # Copy campaign briefs
            shutil.copytree(Path("dataset") / "campaign_briefs", filtered_db_dir / "campaign_briefs")

            # Run with filtered data
            filtered_output = run_case(case_id, filtered_db_dir)

        # Compare
        if json.dumps(original_output, sort_keys=True) == json.dumps(filtered_output, sort_keys=True):
            print(f"  PASS: {case_id} output identical")
        else:
            print(f"  FAIL: {case_id} output differs!")
            all_passed = False

    return all_passed

if __name__ == "__main__":
    import tempfile
    success = test_leakage()
    print(f"\nLeakage test: {'PASSED' if success else 'FAILED'}")