# Evidence-First Campaign Planner

**HackerRank Orchestrate · December 2026 · Are the Campaigns Working?**

A Python and SQLite agent that turns the campaign archive into auditable budget decisions. For each request, it recommends which ads to fund, how much to spend, and which evidence supports the decision. It leaves budget unallocated when a placement, measurement, or creative requirement cannot be verified by the cutoff.

[Quick start](#quick-start) · [How decisions work](#how-decisions-work) · [Verified results](#verified-results) · [Dataset](#dataset) · [Submission](#submission)

## Verified results

| Check | Verified run |
| --- | ---: |
| Scored requests across 30 campaigns | 500/500 |
| Independent evaluator verdicts cleared | 475 |
| Evidence reviews retained | 25 |
| Hard invariant failures | 0 |
| Regression tests | 37/37 |
| Worked sample allocations and balances | 37/37 |
| Worked primary and secondary metric pairs | 270/270 |
| API calls, total tokens, and API cost | 0 / 0 / $0 |
| Unallocated budget | $9,458 |

The 25 review verdicts cover unresolved evidence such as missing playback records, pending guardrail reports, and comparison pools without a verified counting unit. These are local evaluator results for the supplied dataset. See the [per-case verdicts](code/evaluation/evaluation.md), [usage report](code/evaluation/usage_report.md), and [run fingerprints](code/evaluation/run_fingerprint.json).

## Quick start

Clone this repository and run from its root. Use Python 3.11 and install FFmpeg on your PATH, or point the `ORCHESTRATE_FFMPEG` environment variable to its executable. The verified run used Python 3.11.9, Pillow 11.3.0, and FFmpeg 9.0.2. The original `dataset/` tree is already part of the checkout. If FFmpeg is on PATH, verify it with `ffmpeg -version`.

~~~bash
python -m pip install -r code/requirements.txt
python -B -m unittest discover -s code -p "test_*.py" -v
python -B code/evaluate_samples.py
~~~

Run the offline planner and independent evaluator:

~~~bash
python -c "from pathlib import Path; Path('runs/revised').mkdir(parents=True, exist_ok=True)"
python -B code/main.py --offline --requests dataset/marketing_requests.csv --output output.csv --trace runs/revised/traces.jsonl --run-metadata runs/revised/run.json
python -B code/evaluation/coverage_audit.py --output runs/revised/coverage.json
python -B code/evaluation/main.py --output output.csv --trace runs/revised/traces.jsonl --coverage runs/revised/coverage.json --report runs/revised/validation.json
~~~

The planner produces the root `output.csv` and a decision trace for each case. Compare the CSV and trace SHA-256 values in `runs/revised/run.json` with the [verified run fingerprint](code/evaluation/run_fingerprint.json). The verified release reproduced both files byte for byte in a fresh extraction.

## How decisions work

~~~mermaid
flowchart LR
  R["Marketing request and as_of cutoff"] --> E["Cutoff-safe SQLite evidence"]
  E --> C["Creative clearance and comparison checks"]
  C --> P["Budget planner"]
  P --> O["Allocations, balance, and decision trace"]
  E --> V["Independent evaluator"]
  O --> V
~~~

1. **Retrieve the exact delivery.** Join the campaign, ad, scope, and delivery records. Apply the request cutoff to outcomes, secondary reports, and spending limits. Keep unsettled observations visible in the trace.
2. **Verify placement requirements.** Match body copy, CTA, and the served crop or video interval to the signed requirement. Reviewed observations carry the asset hash and the exact time or window.
3. **Evaluate comparisons and allocate in cents.** Use settled, compatible operands and apply exact guardrail arithmetic. Publish a pooled result only when the counting units and assignment support it. Price future tests independently from the current rollout.
4. **Independently audit the plan.** Reopen the source records and verify eligibility, budgets, caps, sourced metrics, comparison membership, and material creative claims.

### Worked decision · Samsung Fold8

The California teaser renewal required the cast-led “Samsung presents” introduction. In `case_216`, it appears at **0.459 s** in the 0–5.2 s cut for `ad_195`. The other served cut lacks that introduction. With a measured return rate of **28/427 = 6.56%**, `ad_195` cleared the 10% limit and received the full **$160** scope allocation. The trace ties the booking to `ad-limit_783`, `delivery_2083`, and `video-segment_522` through `video-segment_524`.

| Component | Entry point |
| --- | --- |
| Run scored requests or a sample CSV | [`code/main.py`](code/main.py) |
| Retrieve and join evidence by cutoff | [`code/evidence.py`](code/evidence.py) |
| Calculate allocations and guardrails | [`code/planner.py`](code/planner.py) |
| Verify creative requirements | [`code/creative.py`](code/creative.py), [`code/creative_observations.json`](code/creative_observations.json) |
| Inspect exact video windows | [`code/inspect_render.py`](code/inspect_render.py) |
| Evaluate worked examples and scored outcomes | [`code/evaluate_samples.py`](code/evaluate_samples.py), [`code/evaluation/main.py`](code/evaluation/main.py) |

For implementation details and how to reproduce creative observations, see the [agent documentation](code/README.md).

## Dataset

The supplied performance figures are synthetic. Each request is independent. Join by `case_id`, `campaign_id`, `scope_id`, `ad_id`, and `delivery_id` as appropriate.

| Source | What it supplies |
| --- | --- |
| [Requests](dataset/marketing_requests.csv) and [campaign briefs](dataset/campaign_briefs/) | Goals, budgets, guardrails, decision dates, and qualifying events |
| [Scope rules](dataset/case_scopes.sqlite) and [ad limits](dataset/ad_limits.sqlite) | Eligibility, spending ceilings, and dated trafficking requirements |
| [Catalog](dataset/ads.sqlite), [media](dataset/media/), and [video segments](dataset/video_segment_metrics.sqlite) | Ad copy, CTA, original creative, and reported playback ranges |
| [Deliveries](dataset/delivery_report.sqlite), [outcomes](dataset/outcome_reports.sqlite), and [secondary reports](dataset/secondary_reports.sqlite) | Spend and dated observations used to form metric operands |
| [A/B tests](dataset/ab_tests.sqlite) | Arm membership and controlled-comparison records |
| [Sample requests](dataset/sample_marketing_requests.csv) and [worked plans](dataset/sample_output.csv) | Acceptance cases for the sample evaluator |

See the [challenge contract](problem_statement.md), [CSV template](dataset/output.csv), and [JSON field guide](dataset/output_json.md) for the input and output formats.

## Submission

Use [SUBMISSION.md](SUBMISSION.md) for the official `code.zip`, `output.csv`, and `chat_transcript.zip` layout. The source repository carries the runnable agent, evaluation reports, and kickoff dataset. Generate the CSV and scored traces locally using the quick start. Keep the development log and coding-session exports local for the separate transcript upload. See [AGENTS.md](AGENTS.md) and the [trace instructions](agent_trace_instructions.md).

Starter repository provided by [HackerRank](https://github.com/interviewstreet/hackerrank-orchestrate-december26).
