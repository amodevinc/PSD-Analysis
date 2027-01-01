"""Conditional failure estimates from the published survival table."""

import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

YEARS = (1, 2, 3, 5, 7, 10)
LOCATIONS = ("Overall", "Above Ground", "Underground")
SUMMARY = Path(__file__).with_name("survival_insights_summary.csv")


def conditional_failure(at_start, at_end):
    """P(start < T <= end | T > start) for two values of S(t)."""
    if not (
        isfinite(at_start)
        and isfinite(at_end)
        and 0 < at_start <= 1
        and 0 <= at_end <= at_start
    ):
        raise ValueError("Expected 0 ≤ S(end) ≤ S(start) ≤ 1 and S(start) > 0")
    return 1 - at_end / at_start


@dataclass(frozen=True)
class Curve:
    component: str
    location: str
    records: int
    survival: tuple[float, ...]

    @classmethod
    def from_row(cls, row):
        values = tuple(float(row[f"Survival_Prob_{year * 365}d"]) for year in YEARS)
        if any(not 0 <= p <= 1 for p in values) or any(
            b > a for a, b in zip(values, values[1:])
        ):
            raise ValueError("Invalid survival curve")
        records = int(row["Group_Size"])
        if records < 1:
            raise ValueError("Missing records")
        return cls(row["Component_EN"], row["Location_Type_EN"], records, values)

    def risk(self, start, end):
        if start not in YEARS or end not in YEARS or start >= end:
            raise ValueError("Choose two published horizons in increasing order")
        return conditional_failure(
            self.survival[YEARS.index(start)], self.survival[YEARS.index(end)]
        )


def read_curves(path=SUMMARY):
    """Check that the location counts, including Unknown, reconcile to Overall."""
    curves = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            curve = Curve.from_row(row)
            key = (curve.component, curve.location)
            if key in curves:
                raise ValueError(f"Duplicate series {key}")
            curves[key] = curve
    if not curves:
        raise ValueError("No survival estimates")
    for component in {c.component for c in curves.values()}:
        if any((component, loc) not in curves for loc in LOCATIONS):
            raise ValueError(f"Missing series for {component}")
        subtotal = sum(
            c.records
            for c in curves.values()
            if c.component == component and c.location != "Overall"
        )
        if subtotal != curves[component, "Overall"].records:
            raise ValueError(f"Location counts disagree for {component}")
    return {k: v for k, v in curves.items() if v.location in LOCATIONS}
