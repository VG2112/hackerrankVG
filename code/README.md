# CampaignIntel AI

Campaign planning for HackerRank Orchestrate December 2026.

## Run it

Place the supplied `dataset/` beside this `code/` directory. Install Python 3.11 or later, Pillow, imageio-ffmpeg and the Codex CLI. Sign in to the CLI with the account that will run the analysis. From the repository root, run:

```powershell
py -m pip install -r code/requirements.txt
py -m unittest discover -s code/evaluation -p "test_*.py"
py code/main.py --sample
py code/main.py
```

The sample run writes `.intel/samples.csv`. The scored run writes `output.csv`, per case verdicts and traces under `code/traces/`, and reports under `code/evaluation/`. Reruns reuse input hash caches in `.intel/`. Remove `.intel/` to request fresh model judgments. The run performs read-only Codex inference and writes only local outputs.

## Design

`evidence.py` reads the local briefs and SQLite evidence, applies publication and effective dates, computes outcome costs and secondary rates, and makes a deterministic eligible allocation. `experiments.py` reconstructs completed arms and checks signed budget and timing terms. `vision.py` inspects every local still and samples video frames into timestamped contact sheets. `review.py` checks assignment integrity, separate routing safety, and placement specific media windows. `agent.py` asks the language model for case-specific reasoning, test proposals and creative recommendations. `evaluation/main.py` independently checks cutoffs, citations, arithmetic, eligibility, caps, budgets and output structure.

The model receives batched evidence and cached visual observations. Python controls arithmetic, spend rules, schema checks, media frame extraction and source IDs. Completed comparisons combine arms only when their roster and measurement windows support pooling. Peers are benchmarks only. The scored traces preserve model batch and visual observations. No answers are hardcoded from the examples.

The full run uses the default model available through the signed-in Codex CLI. Model routing and subscription token charges are not included in the CLI event record. Token counts are reported from those events. Re-running with a different model or fresh generations may change prose and recommendations.

## Limitations

The independent evaluator checks structural and numerical consistency. It does not certify the model's semantic interpretation of all 500 questions or prove a globally optimal allocation. Review the `REVIEW` verdicts and the case traces for those judgments. Video audio is not transcribed. Video visual analysis uses sampled frames, with a second frame review for placements that specify served windows.
