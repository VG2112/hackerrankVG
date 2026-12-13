"""Render independent case verdicts, usage counts and the review inventory."""

import argparse
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def render(run_dir, summary_path):
    run = _load(run_dir / "run.json")
    inventory = _load(run_dir / "coverage.json")
    audit = _load(run_dir / "validation.json")
    usage = run["usage"]
    counts = audit["judgment_verdicts"]
    n = audit["input_cases"]
    status = [
        "| Check | Result |",
        "|---|---:|",
        f"| Input cases | {n}/500 |",
        f"| Generated rows | {audit['output_rows']}/{n} |",
        f"| Unique output IDs | {audit['unique_output_ids']}/{n} |",
        f"| Traced cases | {audit['traced_cases']}/{n} |",
        f"| Runtime errors | {len(run['errors'])}/{n} |",
        f"| Independently checked cases | {audit['independently_checked_cases']}/{n} |",
        f"| Independent checks require review | {counts.get('review', 0)}/{n} |",
        f"| Independent checks flagged invariant or evidence mismatches | {counts.get('flagged', 0)}/{n} |",
    ]
    check_names = "\n".join(f"- {name.replace('_', ' ')} **{'pass' if value else 'fail'}**"
                            for name, value in audit["structural_checks"].items())
    evaluation = ["# Scored-run evaluation", "", *status, "", "## Structural checks", "", check_names, "",
                  "## Independent and judgment checks", "",
                  "The evaluator reopened the generated CSV and trace. It checked hard constraints and source "
                  "claims against the SQLite inputs. Review verdicts identify unresolved interpretation. "
                  "These verdicts do not measure hidden-set accuracy.", "",
                  "| Case | Verdict | Allocated USD | Issues |", "|---|---|---:|---|"]
    for case, result in audit["case_verdicts"].items():
        issues = ", ".join(sorted({i["code"].replace("_", " ") for i in result["issues"]})) or "—"
        evaluation.append(f"| {case} | {result['verdict'].replace('_', ' ')} | {result['funded_usd']:.2f} | {issues} |")
    _write(HERE / "evaluation.md", evaluation)

    budget = usage["estimated_cost_usd"]
    models = ", ".join(usage["by_model"]) or "None"

    def amount(value, scale=1):
        return "unknown" if value is None else f"{value / scale:g}"

    notes = ["# Scored-run usage", "",
             f"The run produced {run['rows']} rows in {run['duration_seconds']:.3f} seconds. "
             f"Checkout revision `{run['checkout_revision']}`. "
             f"File hashes and effective configuration are in `{run_dir / 'run.json'}`.", "",
             "| Usage | Total | Per request |", "|---|---:|---:|",
             f"| Provider calls | {usage['calls']} | {usage['calls'] / n:g} |",
             f"| Input tokens | {amount(usage['input_tokens'])} | {amount(usage['input_tokens'], n)} |",
             f"| Output tokens | {amount(usage['output_tokens'])} | {amount(usage['output_tokens'], n)} |",
             f"| Estimated costs in USD | {amount(budget)} | {amount(budget, n)} |", "",
             f"API models used **{models}**.", "",
             "## Observation provenance", "",
             "| Source | Events |", "|---|---:|"]
    for origin in ("catalog_record", "reviewed_manifest", "local_decode", "provider_cache", "fresh_provider",
                   "unavailable"):
        notes.append(f"| {origin.replace('_', ' ')} | {usage['observations'].get(origin, 0)} |")
    notes += ["", "The reviewed manifest binds a recorded visual review to the exact asset hash, crop "
             "and applicable timestamp or reviewed window. FFmpeg decodes audio directly. A zero PCM track establishes digital silence "
             "within the checked render. It establishes no spoken content.", "",
             f"Output SHA-256 `{run['output']['sha256']}`.", "",
             f"Trace SHA-256 `{run['trace']['sha256']}`."]
    _write(HERE / "usage_report.md", notes)

    summary = ["# December Orchestrate scored run", "",
               f"Generated in {run['duration_seconds']:.3f} seconds using the offline entry point. "
               f"Actual usage was {usage['calls']} provider calls, {amount(usage['input_tokens'])} input tokens "
               f"and {amount(usage['output_tokens'])} output tokens.", "",
               *status, "", "## Creative and numeric requirements across the inputs", "",
               "The scan follows the request, each case’s eligible options, and the linked catalog and dated "
               "placement records. Categories overlap. Zero unparsed numeric rules means the scan found no "
               "remaining unparsed instances in the patterns it checks.", "",
               "| Category | Cases |", "|---|---:|"]
    for name, item in inventory["categories"].items():
        summary.append(f"| {name.replace('_', ' ')} | {item['count']} |")
    summary += ["", "## Affected IDs by requirement category", ""]
    for name, item in inventory["categories"].items():
        summary += [f"### {name.replace('_', ' ').capitalize()}", "",
                    ", ".join(f"`{case}`" for case in item["case_ids"]) or "None identified.", ""]
    summary += ["## Affected IDs by validation finding", ""]
    for name, item in audit["issue_cases"].items():
        summary += [f"### {name.replace('_', ' ').capitalize()} ({item['count']})", "",
                    ", ".join(f"`{case}`" for case in item["case_ids"]), ""]
    summary += ["## Run fingerprints", "", *notes[-3:]]
    _write(summary_path, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    arguments = parser.parse_args()
    render(arguments.run_dir, arguments.summary)
