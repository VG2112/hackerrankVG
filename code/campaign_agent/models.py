"""Small value objects shared by the planner and the API."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Request:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float
    raw: dict[str, Any] = field(default_factory=dict, compare=False)

    @classmethod
    def from_mapping(cls, row: dict[str, Any]) -> "Request":
        def num(name: str) -> float | None:
            value = row.get(name)
            if value is None or str(value).strip() == "":
                return None
            return float(value)

        return cls(
            case_id=str(row["case_id"]),
            campaign_id=str(row["campaign_id"]),
            question=str(row.get("question") or ""),
            as_of=str(row["as_of"]),
            decision_deadline=str(row.get("decision_deadline") or ""),
            budget_usd=float(row.get("budget_usd") or 0),
            objective=str(row["objective"]),
            success_event=str(row["success_event"]),
            outcome_value_usd=num("outcome_value_usd"),
            incentive_cost_usd=num("incentive_cost_usd"),
            secondary_metric=str(row["secondary_metric"]),
            secondary_operator=str(row["secondary_operator"]),
            secondary_limit_pct=float(row.get("secondary_limit_pct") or 0),
            raw=dict(row),
        )


@dataclass
class Candidate:
    scope: dict[str, Any]
    delivery: dict[str, Any]
    ad: dict[str, Any]
    outcome: dict[str, Any] | None
    secondary: dict[str, Any] | None
    count: int | None
    spend: float
    secondary_value: float | None
    meets_secondary: bool | None
    ad_limit: dict[str, Any] | None
    primary_status: str = "unavailable"
    secondary_status: str = "unavailable"
    fundable: bool = False
    reason: str = ""
    projected_count: int | None = None
    block_price: float | None = None
    contribution: float | None = None
    net: float | None = None
    net_per_dollar: float | None = None
    bound: dict[str, Any] | None = None
    auxiliary: dict[str, Any] = field(default_factory=dict)

    @property
    def cpo(self) -> float | None:
        if self.count is None or self.count <= 0:
            return None
        return self.spend / self.count

    @property
    def scope_id(self) -> str:
        return str(self.scope["scope_id"])

    @property
    def ad_id(self) -> str:
        return str(self.delivery["ad_id"])

    @property
    def delivery_id(self) -> str:
        return str(self.delivery["delivery_id"])

    def key(self) -> tuple[str, str]:
        return (self.scope_id, self.ad_id)


@dataclass
class Allocation:
    ad_id: str
    scope_id: str
    amount: float
    candidate: Candidate | None = None
    label: str = ""
    projected_count: int | None = None
    note: str = ""


@dataclass
class Plan:
    request: Request
    allocations: list[Allocation]
    candidates: list[Candidate]
    brief: dict[str, Any]
    trace: dict[str, Any]
    special: dict[str, Any] = field(default_factory=dict)

    @property
    def spent(self) -> float:
        return round(sum(a.amount for a in self.allocations), 2)

    @property
    def unallocated(self) -> float:
        return round(self.request.budget_usd - self.spent, 2)
