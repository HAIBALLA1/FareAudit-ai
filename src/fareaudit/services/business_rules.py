"""Deterministic project screening rules shared by training and investigation."""

from collections.abc import Callable
from dataclasses import dataclass
from operator import eq, gt, lt
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, FiniteFloat

RuleId = Literal["negative_total", "zero_distance", "high_amount"]
RuleField = Literal["total_amount", "trip_distance"]


class RuleHit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: RuleId
    field: RuleField
    observed_value: FiniteFloat


@dataclass(frozen=True)
class ScreeningRule:
    rule_id: RuleId
    field: RuleField
    compare: Callable[[float | pd.Series, float], bool | pd.Series]
    threshold: float


SCREENING_RULES = (
    ScreeningRule("negative_total", "total_amount", lt, 0),
    ScreeningRule("zero_distance", "trip_distance", eq, 0),
    ScreeningRule("high_amount", "total_amount", gt, 200),
)


def screening_flags(trips: pd.DataFrame) -> pd.DataFrame:
    """Compute the historical alert columns as vectorized comparisons."""
    return pd.DataFrame(
        {
            rule.rule_id: rule.compare(trips[rule.field], rule.threshold)
            for rule in SCREENING_RULES
        },
        index=trips.index,
    )


def check_business_rules(*, trip_distance: float, total_amount: float) -> list[RuleHit]:
    """Return the observed values for triggered FareAudit screening rules."""
    values = {"trip_distance": trip_distance, "total_amount": total_amount}
    return [
        RuleHit(rule_id=rule.rule_id, field=rule.field, observed_value=values[rule.field])
        for rule in SCREENING_RULES
        if rule.compare(values[rule.field], rule.threshold)
    ]
