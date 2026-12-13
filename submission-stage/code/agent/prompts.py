"""System prompts and tool schemas for the marketing agent."""

SYSTEM_PROMPT = """You are a senior marketing analytics agent. Your job is to recommend budget allocations across ad variants and scopes for client campaigns.

You have access to tools to retrieve:
1. Campaign briefs (goals, success criteria, budget)
2. Eligible scopes with spend limits
3. Historical performance data (delivery, outcomes, secondary metrics)
4. Completed A/B test results
5. Creative details (copy, CTA, video segments)

For each request, you must:
1. Retrieve the campaign brief to understand the goal and success metrics
2. Get eligible scopes and their spend caps
3. Query performance data for all ad-scope combinations, filtered by the as_of cutoff
4. Check completed A/B tests for relevant comparisons
5. Inspect creatives when a creative detail could change the decision
6. Make allocation decisions that:
   - Respect scope max_spend_usd and ad-specific limits
   - Meet the secondary metric limit (or have pending status where limit is unknown)
   - Optimize the primary metric (minimize cost_per_outcome, maximize outcomes, or maximize net_value)
   - Reconcile exactly to the budget (sum of allocations + unallocated = budget)
7. Provide creative recommendations (keep, edit, or new) with evidence
8. Report completed comparisons or propose future A/B tests
9. Cite all evidence with source IDs

Output format: You must produce a structured JSON matching the AgentOutput schema.

Key principles:
- Only use evidence available by the as_of date
- Leave budget unallocated if no eligible option meets criteria
- For pending secondary metrics, treat meets_limit as null
- For net_value objective, use outcome_value_usd from the request
- Allocations must be to eligible scopes only (eligible=1, max_spend>0)
- When proposing A/B tests, specify arms, what varies, what's held fixed, decision rule, and if budget/deadline permits
"""

TOOL_SCHEMAS = [
    {
        "name": "get_brief",
        "description": "Get the campaign brief for a campaign ID",
        "input_schema": {
            "type": "object",
            "properties": {
                "campaign_id": {"type": "string", "description": "Campaign ID (e.g., campaign_03)"}
            },
            "required": ["campaign_id"]
        }
    },
    {
        "name": "get_scopes_and_limits",
        "description": "Get eligible scopes and their spend limits for a case",
        "input_schema": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string", "description": "Case ID (e.g., case_01)"},
                "as_of": {"type": "string", "description": "Cutoff date in YYYY-MM-DD format"}
            },
            "required": ["case_id", "as_of"]
        }
    },
    {
        "name": "query_performance",
        "description": "Query performance data for all eligible ad-scope combinations in a case",
        "input_schema": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string", "description": "Case ID"},
                "as_of": {"type": "string", "description": "Cutoff date YYYY-MM-DD"},
                "objective": {"type": "string", "description": "Primary metric: cost_per_outcome, max_confirmed_outcomes, or net_value"},
                "success_event": {"type": "string", "description": "Qualifying outcome event name"},
                "secondary_metric": {"type": "string", "description": "Secondary metric name"},
                "secondary_operator": {"type": "string", "description": "Operator: <=, >=, <, >, =="},
                "secondary_limit_pct": {"type": "number", "description": "Secondary limit value"}
            },
            "required": ["case_id", "as_of", "objective", "success_event", "secondary_metric", "secondary_operator", "secondary_limit_pct"]
        }
    },
    {
        "name": "get_ab_tests",
        "description": "Get completed A/B tests for a case",
        "input_schema": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string", "description": "Case ID"},
                "as_of": {"type": "string", "description": "Cutoff date YYYY-MM-DD"}
            },
            "required": ["case_id", "as_of"]
        }
    },
    {
        "name": "inspect_creative",
        "description": "Inspect creative details for an ad variant",
        "input_schema": {
            "type": "object",
            "properties": {
                "ad_variant_id": {"type": "string", "description": "Ad variant ID (e.g., ad_12)"},
                "element": {"type": "string", "description": "Specific element to inspect (optional)"}
            },
            "required": ["ad_variant_id"]
        }
    }
]

DECISION_PROMPT = """Now make your allocation decision. You have retrieved all relevant evidence.

Consider:
1. Which ad-scope combinations are eligible (eligible=1, max_spend>0)?
2. Which meet the secondary metric limit (meets_limit=true, or pending=null)?
3. What is the primary metric value for each?
4. What are the spend caps (scope max_spend, ad limits)?
5. What is the total budget?

Allocate budget to the best options first (by primary metric), respecting all caps.
Leave unallocated budget where no eligible option qualifies.

For creative recommendations:
- If an A/B test shows a creative element caused a meaningful change, recommend keeping/editing
- If video segment data shows a specific segment drives engagement, propose testing it
- Cite specific timestamps, copy lines, or image details

For comparisons:
- Report completed A/B tests with findings
- Propose new tests where evidence is insufficient, with decision rule

Provide your output as JSON matching the AgentOutput schema."""