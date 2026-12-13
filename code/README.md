# Campaign planning agent

The agent is a deterministic Python implementation using only the standard library.

## Run from the repository root

```powershell
py code\main.py
py code\evaluation\main.py
```

The first command reads `dataset\marketing_requests.csv` and the supplied SQLite
databases, then generates `output.csv` at the repository root. The second command
checks the generated file and writes the full-run reports under `code\evaluation\`.
It also writes one JSONL audit trace per scored case.

## Decision flow

For each request, the agent filters case scopes to eligible placements, joins
delivery IDs to the requested qualifying outcome and secondary metric, and ignores
records published after `as_of`. It pools counts within the same ad and scope,
applies the request's secondary operator, then ranks only candidates with confirmed
primary results and a confirmed secondary-limit pass. Cost-per-outcome plans prefer
the lowest confirmed cost; net-value plans prioritize positive contribution per
observed ad dollar. Explicit indivisible-block and full-budget alternatives use
reservation terms and report projected qualifying outcomes or net value. Scope
caps and applicable ad-specific spend/capacity limits constrain the allocation.

The output includes relevant report IDs and delivery IDs. Completed comparison
assignments are surfaced only when their delivery arms belong to the case's scopes
and client campaign. Creative suggestions use the catalog and, where available,
video-segment records. The evaluator checks row coverage, JSON arrays, budget
reconciliation, eligibility, campaign membership, reported source IDs, confirmed
metrics for funded placements, and scope/ad spend caps. It also checks all 37
worked-sample allocations against `sample_output.csv`.

The evaluator is intentionally conservative and does not establish causal claims
or verify every special business rule or creative interpretation. Review the
generated per-case verdicts and output against `problem_statement.md` and the
worked examples before submission.

## Reproducibility and cost

There are no third-party packages, hosted model calls, model tokens, or model
costs. Results are deterministic for the supplied input files.
