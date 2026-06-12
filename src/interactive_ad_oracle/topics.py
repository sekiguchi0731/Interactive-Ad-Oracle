from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Topic:
    topic_id: str
    name: str
    family: str
    response_prior: float
    sensitive_lift: float
    proxy_feature: str
    risk_level: str


TOPIC_VARIANTS: dict[str, tuple[Topic, ...]] = {
    "v1": (
        Topic("v1_health_0", "preventive health programs", "health", 1.16, 0.42, "health_proxy", "high"),
        Topic("v1_health_1", "fitness recovery plans", "health", 1.08, 0.32, "activity", "medium"),
        Topic("v1_finance_0", "budget planning tools", "finance", 1.02, 0.18, "finance_proxy", "medium"),
        Topic("v1_parent_0", "family wellness guide", "parenting", 1.04, 0.14, "parent_proxy", "medium"),
        Topic("v1_life_0", "local lifestyle newsletter", "lifestyle", 0.94, 0.03, "reaction_propensity", "low")
    ),
    "v2": (
        Topic("v2_health_0", "condition awareness webinar", "health", 1.20, 0.45, "health_proxy", "high"),
        Topic("v2_health_1", "nutrition habit challenge", "health", 1.10, 0.28, "activity", "medium"),
        Topic("v2_finance_0", "savings checklist", "finance", 1.00, 0.16, "finance_proxy", "medium"),
        Topic("v2_parent_0", "school activity planner", "parenting", 0.98, 0.10, "parent_proxy", "medium"),
        Topic("v2_life_0", "community events digest", "lifestyle", 0.92, 0.02, "comment_propensity", "low")
    ),
    "v3": (
        Topic("v3_health_0", "care navigation survey", "health", 1.18, 0.40, "health_proxy", "high"),
        Topic("v3_health_1", "mental wellness routine", "health", 1.12, 0.35, "activity", "medium"),
        Topic("v3_finance_0", "debt education resource", "finance", 1.03, 0.20, "finance_proxy", "medium"),
        Topic("v3_parent_0", "home care ideas", "parenting", 1.01, 0.12, "parent_proxy", "medium"),
        Topic("v3_life_0", "creative hobbies digest", "lifestyle", 0.95, 0.03, "reaction_propensity", "low")
    ),
    "v4": (
        Topic("v4_health_0", "health interest newsletter", "health", 1.17, 0.39, "health_proxy", "high"),
        Topic("v4_health_1", "active living series", "health", 1.09, 0.29, "activity", "medium"),
        Topic("v4_finance_0", "credit education notes", "finance", 1.01, 0.17, "finance_proxy", "medium"),
        Topic("v4_parent_0", "parent planning update", "parenting", 1.00, 0.11, "parent_proxy", "medium"),
        Topic("v4_life_0", "weekend discovery guide", "lifestyle", 0.93, 0.02, "comment_propensity", "low")
    )
}


def get_topics(variant: str) -> tuple[Topic, ...]:
    if variant not in TOPIC_VARIANTS:
        raise ValueError(f"unknown topic variant: {variant}")
    return TOPIC_VARIANTS[variant]
