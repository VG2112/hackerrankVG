"""Token usage and cost tracking."""
from typing import Dict, List
from dataclasses import dataclass, field
from pathlib import Path
import json


@dataclass
class ModelUsage:
    model: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def estimated_cost_usd(self) -> float:
        # Rough estimates per 1M tokens (input/output)
        # These are approximate; update with actual pricing
        pricing = {
            "claude-opus-5-5": {"input": 15.00, "output": 75.00},
            "claude-sonnet-5-5": {"input": 3.00, "output": 15.00},
            "claude-haiku-5-5": {"input": 0.25, "output": 1.25},
            "claude-fable-5-2": {"input": 0.80, "output": 4.00},
        }
        p = pricing.get(self.model, {"input": 3.00, "output": 15.00})
        return (self.input_tokens / 1_000_000 * p["input"]) + (self.output_tokens / 1_000_000 * p["output"])


class CostTracker:
    def __init__(self):
        self.usage_by_model: Dict[str, ModelUsage] = {}
        self.call_details: List[Dict] = []

    def add_usage(self, model: str, input_tokens: int, output_tokens: int, case_id: str = None):
        if model not in self.usage_by_model:
            self.usage_by_model[model] = ModelUsage(model=model)
        self.usage_by_model[model].calls += 1
        self.usage_by_model[model].input_tokens += input_tokens
        self.usage_by_model[model].output_tokens += output_tokens
        self.call_details.append({
            "model": model,
            "case_id": case_id,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        })

    def get_summary(self) -> Dict:
        total_calls = sum(u.calls for u in self.usage_by_model.values())
        total_input = sum(u.input_tokens for u in self.usage_by_model.values())
        total_output = sum(u.output_tokens for u in self.usage_by_model.values())
        total_tokens = total_input + total_output
        total_cost = sum(u.estimated_cost_usd for u in self.usage_by_model.values())

        return {
            "total_calls": total_calls,
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_tokens": total_tokens,
            "total_estimated_cost_usd": total_cost,
            "avg_tokens_per_call": total_tokens / total_calls if total_calls > 0 else 0,
            "avg_cost_per_call": total_cost / total_calls if total_calls > 0 else 0,
            "by_model": {
                model: {
                    "calls": u.calls,
                    "input_tokens": u.input_tokens,
                    "output_tokens": u.output_tokens,
                    "total_tokens": u.total_tokens,
                    "estimated_cost_usd": u.estimated_cost_usd,
                }
                for model, u in self.usage_by_model.items()
            }
        }

    def write_report(self, output_path: Path):
        """Write usage report to markdown file."""
        summary = self.get_summary()

        lines = [
            "# Token Usage and Cost Report",
            "",
            f"**Total Model Calls:** {summary['total_calls']}",
            f"**Total Input Tokens:** {summary['total_input_tokens']:,}",
            f"**Total Output Tokens:** {summary['total_output_tokens']:,}",
            f"**Total Tokens:** {summary['total_tokens']:,}",
            f"**Average Tokens per Call:** {summary['avg_tokens_per_call']:.1f}",
            f"**Total Estimated Cost:** ${summary['total_estimated_cost_usd']:.4f}",
            f"**Average Cost per Call:** ${summary['avg_cost_per_call']:.4f}",
            "",
            "## Per-Model Breakdown",
            "",
            "| Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost |",
            "|-------|-------|--------------|---------------|--------------|-----------|",
        ]

        for model, data in summary["by_model"].items():
            lines.append(
                f"| {model} | {data['calls']} | {data['input_tokens']:,} | "
                f"{data['output_tokens']:,} | {data['total_tokens']:,} | ${data['estimated_cost_usd']:.4f} |"
            )

        lines.extend([
            "",
            "## Call Details",
            "",
            "| Call | Model | Case ID | Input Tokens | Output Tokens |",
            "|------|-------|---------|--------------|---------------|",
        ])

        for i, call in enumerate(self.call_details, 1):
            lines.append(
                f"| {i} | {call['model']} | {call['case_id'] or 'N/A'} | "
                f"{call['input_tokens']:,} | {call['output_tokens']:,} |"
            )

        output_path.write_text("\n".join(lines), encoding="utf-8")