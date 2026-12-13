#!/usr/bin/env python3
"""Evaluator for the marketing agent."""
import json
import csv
from pathlib import Path
import sys

# Add code directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluator.checks import run_all_checks, load_sample_output
from data.loader import get_case_request
from agent.models import AgentOutput, Allocation, DecisionMetric, PrimaryMetric, SecondaryMetric, MetricStatus, Operator, ScopeRef, CreativeRecommendation, Comparison, EvidenceRef
from main import run_sample_cases


def evaluate_sample_cases(agent_output_path: Path) -> str:
    """Evaluate agent output against sample cases."""
    # First run the engine on sample cases
    print("Running engine on sample cases for evaluation...")
    sample_results = run_sample_cases()

    sample_output = load_sample_output()

    report_lines = [
        "# Evaluation Report",
        "",
        f"Evaluated {len(sample_output)} sample cases against agent output.",
        "",
        "## Summary",
        "",
    ]

    total_checks = 0
    passed_checks = 0
    case_results = {}

    for case_id in sorted(sample_output.keys()):
        if case_id not in sample_results:
            report_lines.append(f"### {case_id}: MISSING FROM AGENT OUTPUT")
            continue

        request_data = get_case_request(case_id)
        if not request_data:
            report_lines.append(f"### {case_id}: REQUEST DATA NOT FOUND")
            continue

        output = sample_results[case_id]
        # Convert to AgentOutput for checks
        agent_out = AgentOutput(
            allocations=[Allocation(**a) for a in output["allocations"]],
            unallocated_budget_usd=output["unallocated_budget_usd"],
            decision_metrics=[DecisionMetric(**dm) for dm in output["decision_metrics"]],
            creative_recommendations=[],
            comparisons=[],
            evidence_refs=[],
            rationale=output["rationale"],
        )
        checks = run_all_checks(agent_out, case_id, request_data)

        case_passed = sum(1 for c in checks if c.passed)
        case_total = len(checks)
        total_checks += case_total
        passed_checks += case_passed

        status = "PASS" if case_passed == case_total else "FAIL"
        report_lines.append(f"### {case_id}: {status} ({case_passed}/{case_total} checks passed)")

        for check in checks:
            icon = "✅" if check.passed else "❌"
            report_lines.append(f"- {icon} **{check.check_name}**: {check.message}")

        case_results[case_id] = {
            "status": status,
            "passed": case_passed,
            "total": case_total,
            "checks": [{"name": c.check_name, "passed": c.passed, "message": c.message} for c in checks]
        }

    if total_checks > 0:
        report_lines.insert(4, f"**Overall:** {passed_checks}/{total_checks} checks passed ({100*passed_checks/total_checks:.1f}%)")
    else:
        report_lines.insert(4, "**Overall:** No sample cases found in agent output to evaluate.")
    report_lines.insert(5, "")

    report_lines.extend([
        "",
        "## Detailed Results",
        "",
    ])

    for case_id, result in sorted(case_results.items()):
        report_lines.append(f"### {case_id} — {result['status']}")
        report_lines.append(f"- Checks passed: {result['passed']}/{result['total']}")
        for check in result["checks"]:
            icon = "✅" if check["passed"] else "❌"
            report_lines.append(f"  - {icon} {check['name']}: {check['message']}")
        report_lines.append("")

    return "\n".join(report_lines)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate marketing agent output")
    parser.add_argument("--output", type=str, default="output.csv", help="Agent output CSV to evaluate")
    parser.add_argument("--eval-output", type=str, default="evaluation/evaluation.md", help="Evaluation report output path")
    args = parser.parse_args()

    output_path = Path(args.output)
    if not output_path.exists():
        print(f"Output file not found: {output_path}")
        sys.exit(1)

    report = evaluate_sample_cases(output_path)

    eval_path = Path(args.eval_output)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(report, encoding="utf-8")
    print(f"Evaluation report written to {eval_path}")
    print(report)


if __name__ == "__main__":
    main()