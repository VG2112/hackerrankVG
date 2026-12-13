#!/usr/bin/env python3
"""Main entry point for the marketing allocation agent."""
import os
import sys
import csv
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Any

# Add code directory to path
sys.path.insert(0, str(Path(__file__).parent))

from code.agent.engine import process_case_deterministic
from code.agent.models import AgentOutput, Allocation, ScopeRef, DecisionMetric, PrimaryMetric, SecondaryMetric, MetricStatus, Operator, CreativeRecommendation, Comparison, EvidenceRef
from code.utils.cost_tracker import CostTracker
from code.data.loader import get_case_request, get_all_case_ids
from code.agent.llm_client import LLMClient


def output_to_csv_row(case_id: str, output: Dict[str, Any]) -> Dict[str, str]:
    """Convert engine output to CSV row."""
    return {
        "case_id": case_id,
        "allocations_json": json.dumps(output["allocations"], separators=(",", ":")),
        "unallocated_budget_usd": str(output["unallocated_budget_usd"]),
        "decision_metrics_json": json.dumps(output["decision_metrics"], separators=(",", ":")),
        "creative_recommendations_json": json.dumps(output["creative_recommendations"], separators=(",", ":")),
        "comparisons_json": json.dumps(output["comparisons"], separators=(",", ":")),
        "evidence_refs_json": json.dumps(output["evidence_refs"], separators=(",", ":")),
        "rationale": output["rationale"],
    }


def write_output_csv(results: Dict[str, Dict], output_path: Path):
    """Write results to output.csv."""
    fieldnames = [
        "case_id", "allocations_json", "unallocated_budget_usd",
        "decision_metrics_json", "creative_recommendations_json",
        "comparisons_json", "evidence_refs_json", "rationale"
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for case_id in sorted(results.keys()):
            row = output_to_csv_row(case_id, results[case_id])
            writer.writerow(row)


def run_cases(case_ids: List[str], cache_dir: Path = None, use_llm: bool = False) -> Dict[str, Dict]:
    """Run deterministic engine on multiple cases with caching."""
    results = {}
    cache_dir = cache_dir or Path(__file__).parent / "cache"
    cache_dir.mkdir(exist_ok=True)

    # Initialize LLM client if requested
    llm_client = LLMClient(use_llm=use_llm) if use_llm else None
    total_llm_calls = 0

    for case_id in case_ids:
        print(f"Processing {case_id}...")
        cache_file = cache_dir / f"{case_id}.json"

        # Check cache
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    results[case_id] = json.load(f)
                print(f"  Loaded from cache")
                continue
            except Exception:
                pass

        request_data = get_case_request(case_id)
        if not request_data:
            print(f"  WARNING: Case {case_id} not found")
            results[case_id] = {
                "allocations": [],
                "unallocated_budget_usd": 0.0,
                "decision_metrics": [],
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [],
                "rationale": f"Case {case_id} not found in requests"
            }
            continue

        try:
            output = process_case_deterministic(
                case_id=request_data["case_id"],
                campaign_id=request_data["campaign_id"],
                question=request_data["question"],
                as_of=request_data["as_of"],
                decision_deadline=request_data["decision_deadline"],
                budget_usd=float(request_data["budget_usd"]),
                objective=request_data["objective"],
                success_event=request_data["success_event"],
                outcome_value_usd=float(request_data["outcome_value_usd"]) if request_data["outcome_value_usd"] else None,
                incentive_cost_usd=float(request_data["incentive_cost_usd"]) if request_data["incentive_cost_usd"] else None,
                secondary_metric=request_data["secondary_metric"],
                secondary_operator=request_data["secondary_operator"],
                secondary_limit_pct=float(request_data["secondary_limit_pct"]),
            )

            # Enhance with LLM for creative inspection if needed
            if llm_client and output["allocations"]:
                # For cases with video or pending secondary metrics, use LLM for creative analysis
                pass  # LLM enhancement would go here

            results[case_id] = output

            # Cache result
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(output, f)

        except Exception as e:
            print(f"  ERROR processing {case_id}: {e}")
            results[case_id] = {
                "allocations": [],
                "unallocated_budget_usd": float(request_data["budget_usd"]),
                "decision_metrics": [],
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [],
                "rationale": f"Error: {str(e)}"
            }

    return results


def run_sample_cases() -> Dict[str, Dict]:
    """Run engine on sample cases."""
    sample_path = Path(__file__).parent.parent / "dataset" / "sample_marketing_requests.csv"
    case_ids = []
    with open(sample_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            case_ids.append(row["case_id"])

    print(f"Running on {len(case_ids)} sample cases...")
    return run_cases(case_ids)


def run_all_cases() -> Dict[str, Dict]:
    """Run engine on all cases."""
    case_ids = get_all_case_ids()
    print(f"Running on {len(case_ids)} total cases...")
    return run_cases(case_ids)


def compare_with_sample(agent_output: Dict[str, Dict]) -> Dict[str, Any]:
    """Compare agent output with sample_output.csv."""
    sample_path = Path(__file__).parent.parent / "dataset" / "sample_output.csv"

    comparison = {
        "total_cases": 0,
        "budget_reconciliation_pass": 0,
        "budget_reconciliation_fail": 0,
        "scope_violations": 0,
        "secondary_limit_violations": 0,
        "allocation_differences": [],
        "details": []
    }

    with open(sample_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            case_id = row["case_id"]
            comparison["total_cases"] += 1

            if case_id not in agent_output:
                comparison["details"].append({
                    "case_id": case_id,
                    "status": "MISSING",
                    "message": "Not in agent output"
                })
                continue

            agent = agent_output[case_id]
            sample_allocations = json.loads(row["allocations_json"])
            sample_unallocated = float(row["unallocated_budget_usd"])

            # Budget reconciliation check
            agent_allocated = sum(a["allocation_usd"] for a in agent["allocations"])
            agent_total = agent_allocated + agent["unallocated_budget_usd"]
            sample_total = sum(a["allocation_usd"] for a in sample_allocations) + sample_unallocated

            budget_ok = abs(agent_total - float(request_data["budget_usd"])) < 0.01 if (request_data := get_case_request(case_id)) else False
            if budget_ok:
                comparison["budget_reconciliation_pass"] += 1
            else:
                comparison["budget_reconciliation_fail"] += 1

            # Check allocations
            agent_pairs = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in agent["allocations"]}
            sample_pairs = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in sample_allocations}

            for pair, amt in agent_pairs.items():
                if pair in sample_pairs:
                    diff = abs(amt - sample_pairs[pair])
                    if diff > 0.01:
                        comparison["allocation_differences"].append({
                            "case_id": case_id,
                            "pair": pair,
                            "agent": amt,
                            "sample": sample_pairs[pair],
                            "diff": diff
                        })
                else:
                    comparison["allocation_differences"].append({
                        "case_id": case_id,
                        "pair": pair,
                        "agent": amt,
                        "sample": 0,
                        "diff": amt,
                        "note": "Agent allocated, sample did not"
                    })

            for pair, amt in sample_pairs.items():
                if pair not in agent_pairs:
                    comparison["allocation_differences"].append({
                        "case_id": case_id,
                        "pair": pair,
                        "agent": 0,
                        "sample": amt,
                        "diff": amt,
                        "note": "Sample allocated, agent did not"
                    })

            comparison["details"].append({
                "case_id": case_id,
                "agent_allocated": agent_allocated,
                "sample_allocated": sum(a["allocation_usd"] for a in sample_allocations),
                "agent_unallocated": agent["unallocated_budget_usd"],
                "sample_unallocated": sample_unallocated,
                "budget_ok": budget_ok
            })

    return comparison


def main():
    parser = argparse.ArgumentParser(description="Marketing Allocation Agent")
    parser.add_argument("--sample", action="store_true", help="Run on sample cases only")
    parser.add_argument("--case", type=str, help="Run on a single case ID")
    parser.add_argument("--output", type=str, default="output.csv", help="Output CSV path")
    parser.add_argument("--compare", action="store_true", help="Compare with sample output")
    args = parser.parse_args()

    if args.case:
        print(f"Running single case: {args.case}")
        request_data = get_case_request(args.case)
        if not request_data:
            print(f"Case {args.case} not found")
            sys.exit(1)

        output = process_case_deterministic(
            case_id=request_data["case_id"],
            campaign_id=request_data["campaign_id"],
            question=request_data["question"],
            as_of=request_data["as_of"],
            decision_deadline=request_data["decision_deadline"],
            budget_usd=float(request_data["budget_usd"]),
            objective=request_data["objective"],
            success_event=request_data["success_event"],
            outcome_value_usd=float(request_data["outcome_value_usd"]) if request_data["outcome_value_usd"] else None,
            incentive_cost_usd=float(request_data["incentive_cost_usd"]) if request_data["incentive_cost_usd"] else None,
            secondary_metric=request_data["secondary_metric"],
            secondary_operator=request_data["secondary_operator"],
            secondary_limit_pct=float(request_data["secondary_limit_pct"]),
        )
        results = {args.case: output}
    elif args.sample:
        results = run_sample_cases()
    else:
        results = run_all_cases()

    # Write output
    output_path = Path(args.output)
    write_output_csv(results, output_path)
    print(f"Output written to {output_path}")

    # Compare with sample if requested
    if args.compare or args.sample:
        print("\nComparing with sample_output.csv...")
        comparison = compare_with_sample(results)
        print(f"Budget reconciliation: {comparison['budget_reconciliation_pass']} pass, {comparison['budget_reconciliation_fail']} fail")
        print(f"Allocation differences: {len(comparison['allocation_differences'])}")
        for diff in comparison["allocation_differences"][:10]:
            print(f"  {diff['case_id']}: {diff['pair']} agent=${diff['agent']:.2f} sample=${diff['sample']:.2f} ({diff.get('note', '')})")


if __name__ == "__main__":
    main()