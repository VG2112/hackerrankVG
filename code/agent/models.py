"""Pydantic models for structured agent output."""
from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field
from enum import Enum


class MetricStatus(str, Enum):
    confirmed = "confirmed"
    pending = "pending"
    unavailable = "unavailable"
    partial_window = "partial_window"
    projected = "projected"


class Operator(str, Enum):
    le = "<="
    ge = ">="
    lt = "<"
    gt = ">"
    eq = "=="


class ScopeRef(BaseModel):
    scope_id: str


class Allocation(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float


class PrimaryMetric(BaseModel):
    name: str
    value: Optional[float]
    unit: str
    status: MetricStatus


class SecondaryMetric(BaseModel):
    name: str
    value: Optional[float]
    unit: str
    status: MetricStatus
    operator: Operator
    limit: float
    meets_limit: Optional[bool] = None


class DecisionMetric(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    primary: PrimaryMetric
    secondary: SecondaryMetric
    spend_usd: Optional[float] = None
    qualifying_outcomes: Optional[int] = None


class CreativeRecommendation(BaseModel):
    ad_variant_id: Optional[str] = None  # null for new creative ideas
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class ComparisonArm(BaseModel):
    arm_id: Optional[str] = None
    name: str


class Comparison(BaseModel):
    status: str  # "analyzed" or "proposed"
    comparison_id: Optional[str] = None
    arms: List[str]  # arm IDs or names
    varied: List[str]
    held_fixed: List[str]
    finding: Optional[str] = None  # for analyzed
    decision_rule: Optional[str] = None  # for proposed
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None
    primary_results: Optional[Dict[str, Any]] = None
    secondary_results: Optional[Dict[str, Any]] = None


class EvidenceRef(BaseModel):
    source_id: str
    detail: str


class AgentOutput(BaseModel):
    allocations: List[Allocation] = Field(default_factory=list)
    unallocated_budget_usd: float
    decision_metrics: List[DecisionMetric] = Field(default_factory=list)
    creative_recommendations: List[CreativeRecommendation] = Field(default_factory=list)
    comparisons: List[Comparison] = Field(default_factory=list)
    evidence_refs: List[EvidenceRef] = Field(default_factory=list)
    rationale: str


class PerformanceRecord(BaseModel):
    """Internal model for computed performance per (ad, scope)."""
    ad_variant_id: str
    scope_id: str
    spend_usd: float
    qualifying_outcomes: int
    primary_metric_name: str
    primary_metric_value: Optional[float]
    primary_metric_status: MetricStatus
    secondary_metric_name: str
    secondary_metric_value: Optional[float]
    secondary_metric_status: MetricStatus
    secondary_operator: Operator
    secondary_limit: float
    secondary_meets_limit: Optional[bool]
    scope_max_spend: float
    ad_limit_max_spend: Optional[float] = None
    ad_limit_remaining_capacity: Optional[int] = None
    delivery_ids: List[str]
    outcome_report_ids: List[str]
    secondary_report_ids: List[str]