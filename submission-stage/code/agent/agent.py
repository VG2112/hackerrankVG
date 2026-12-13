"""Main marketing agent with LLM tool-use loop."""
import json
import os
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

import anthropic
from anthropic.types import ToolUseBlock, TextBlock

from code.agent.tools import (
    get_brief,
    get_scopes_and_limits,
    query_performance,
    get_ab_tests,
    inspect_creative,
)
from code.agent.models import AgentOutput, Allocation, ScopeRef, DecisionMetric, PrimaryMetric, SecondaryMetric, MetricStatus, Operator, CreativeRecommendation, Comparison, EvidenceRef
from code.agent.prompts import SYSTEM_PROMPT, TOOL_SCHEMAS, DECISION_PROMPT
from code.utils.cost_tracker import CostTracker


@dataclass
class CaseRequest:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: Optional[float]
    incentive_cost_usd: Optional[float]
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float


class MarketingAgent:
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-opus-5-5"):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY must be set in environment or passed to constructor")
        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.model = model
        self.cost_tracker = CostTracker()

    def _call_tool(self, name: str, args: Dict[str, Any]) -> Any:
        """Execute a tool by name."""
        tools = {
            "get_brief": get_brief,
            "get_scopes_and_limits": get_scopes_and_limits,
            "query_performance": query_performance,
            "get_ab_tests": get_ab_tests,
            "inspect_creative": inspect_creative,
        }
        if name not in tools:
            return {"error": f"Unknown tool: {name}"}
        return tools[name](**args)

    def _run_agent_loop(self, request: CaseRequest) -> AgentOutput:
        """Run the agent tool-use loop for a single case."""

        # Build initial context
        context = f"""Case: {request.case_id}
Campaign: {request.campaign_id}
Question: {request.question}
As of: {request.as_of}
Budget: ${request.budget_usd:.2f}
Objective: {request.objective}
Success event: {request.success_event}
Outcome value: ${request.outcome_value_usd if request.outcome_value_usd else 'N/A'}
Incentive cost: ${request.incentive_cost_usd if request.incentive_cost_usd else 'N/A'}
Secondary metric: {request.secondary_metric} {request.secondary_operator} {request.secondary_limit_pct}%
Deadline: {request.decision_deadline}

{DECISION_PROMPT}"""

        messages = [
            {"role": "user", "content": context}
        ]

        # Tool definitions for Anthropic
        tool_defs = []
        for schema in TOOL_SCHEMAS:
            tool_defs.append({
                "name": schema["name"],
                "description": schema["description"],
                "input_schema": schema["input_schema"]
            })

        max_turns = 15
        for turn in range(max_turns):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=8000,
                system=SYSTEM_PROMPT,
                messages=messages,
                tools=tool_defs,
                tool_choice={"type": "auto"}
            )

            # Track token usage
            self.cost_tracker.add_usage(
                model=self.model,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens
            )

            # Check for tool use
            tool_uses = [block for block in response.content if isinstance(block, ToolUseBlock)]

            if not tool_uses:
                # No tool use - should be final answer
                text_content = "".join(block.text for block in response.content if isinstance(block, TextBlock))
                try:
                    # Parse JSON from response
                    output_data = json.loads(text_content)
                    return AgentOutput(**output_data)
                except json.JSONDecodeError:
                    # Try to extract JSON from text
                    import re
                    json_match = re.search(r'\{.*\}', text_content, re.DOTALL)
                    if json_match:
                        output_data = json.loads(json_match.group())
                        return AgentOutput(**output_data)
                    raise ValueError(f"Could not parse JSON from response: {text_content[:500]}")

            # Add assistant message with tool uses
            messages.append({"role": "assistant", "content": response.content})

            # Execute tools and collect results
            tool_results = []
            for tool_use in tool_uses:
                result = self._call_tool(tool_use.name, tool_use.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,
                    "content": json.dumps(result, default=str)
                })

            # Add tool results
            messages.append({"role": "user", "content": tool_results})

        raise RuntimeError(f"Agent did not complete within {max_turns} turns")

    def process_case(self, request: CaseRequest) -> AgentOutput:
        """Process a single marketing request."""
        return self._run_agent_loop(request)

    def process_all_cases(self, case_ids: List[str]) -> Dict[str, AgentOutput]:
        """Process multiple cases."""
        results = {}
        for case_id in case_ids:
            print(f"Processing {case_id}...")
            request_data = get_case_request(case_id)
            if not request_data:
                print(f"  WARNING: Case {case_id} not found")
                continue

            request = CaseRequest(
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

            try:
                output = self.process_case(request)
                results[case_id] = output
            except Exception as e:
                print(f"  ERROR processing {case_id}: {e}")
                # Create empty output on error
                results[case_id] = AgentOutput(
                    allocations=[],
                    unallocated_budget_usd=request.budget_usd,
                    decision_metrics=[],
                    creative_recommendations=[],
                    comparisons=[],
                    evidence_refs=[],
                    rationale=f"Error: {str(e)}"
                )

        return results


def get_case_request(case_id: str) -> Optional[Dict[str, Any]]:
    """Get a single marketing request by case_id from either main or sample file."""
    import csv
    from pathlib import Path
    DATA_DIR = Path(__file__).parent.parent.parent / "dataset"

    # Try main file first
    requests_path = DATA_DIR / "marketing_requests.csv"
    with open(requests_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["case_id"] == case_id:
                return dict(row)

    # Try sample file
    sample_path = DATA_DIR / "sample_marketing_requests.csv"
    with open(sample_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["case_id"] == case_id:
                return dict(row)

    return None