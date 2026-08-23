"""Deterministic health/change evaluation for the SignalDesk challenge.

Design goals:
- compare only within the same workflow + source;
- use recent clean observations as the operational baseline;
- keep alerts separate from causal/change verdicts;
- treat model confidence as diagnostic, not quality evidence;
- expose every rule so the output is explainable.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


CORE_METRICS = ("completion_rate", "acceptance_rate", "user_rating")
SUPPORTING_METRICS = ("avg_minutes_saved", "review_rate")
HEALTH_METRICS = CORE_METRICS + SUPPORTING_METRICS

# Adverse thresholds for point-in-time health monitoring.
# Rate thresholds are percentage-point deltas represented as fractions.
HEALTH_THRESHOLDS = {
    "completion_rate": {"watch": 0.05, "critical": 0.10, "better": "higher"},
    "acceptance_rate": {"watch": 0.05, "critical": 0.10, "better": "higher"},
    "user_rating": {"watch": 0.25, "critical": 0.50, "better": "higher"},
    "avg_minutes_saved": {"watch": 0.10, "critical": 0.20, "better": "higher", "relative": True},
    "review_rate": {"watch": 0.05, "critical": 0.10, "better": "lower"},
}

# Noise/material bands for pre/post change evaluation.
CHANGE_THRESHOLDS = {
    "completion_rate": {"noise": 0.02, "material": 0.05, "better": "higher"},
    "acceptance_rate": {"noise": 0.02, "material": 0.05, "better": "higher"},
    "user_rating": {"noise": 0.15, "material": 0.25, "better": "higher"},
    "avg_minutes_saved": {"noise": 0.05, "material": 0.10, "better": "higher", "relative": True},
    "review_rate": {"noise": 0.02, "material": 0.05, "better": "lower"},
}

HARD_EXCLUSION_PATTERNS = {
    "demo_account_traffic": "traffic spike from demo account",
    "duplicate_export": "duplicate export row",
}

REVIEW_POLICY_PATTERN = "review policy changed"


@dataclass
class MetricSignal:
    metric: str
    baseline: Optional[float]
    current: Optional[float]
    delta: Optional[float]
    delta_kind: str
    severity: str
    direction: str
    comparable: bool = True
    reason: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HealthResult:
    workflow: str
    source: str
    date: str
    status: str
    baseline_dates: List[str]
    signals: Dict[str, MetricSignal]
    caveats: List[str]
    confidence_divergence: bool
    excluded_current: bool = False

    def to_dict(self) -> dict:
        out = asdict(self)
        out["signals"] = {k: v.to_dict() for k, v in self.signals.items()}
        return out


@dataclass
class ChangeResult:
    workflow: str
    source: str
    change_date: str
    verdict: str
    pre_dates: List[str]
    post_dates: List[str]
    signals: Dict[str, MetricSignal]
    caveats: List[str]
    confidence_divergence: bool

    def to_dict(self) -> dict:
        out = asdict(self)
        out["signals"] = {k: v.to_dict() for k, v in self.signals.items()}
        return out


def load_events(path: str) -> pd.DataFrame:
    """Load and normalize the challenge CSV without silently imputing values."""
    df = pd.read_csv(path)
    required = {
        "date", "team", "workflow", "source", "sessions", "completed",
        "accepted_output", "flagged_for_review", "avg_minutes_saved",
        "median_confidence", "user_rating", "notes",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    if out["date"].isna().any():
        raise ValueError("One or more dates could not be parsed.")

    # Normalize casing/whitespace for grouping while preserving the domain labels.
    out["team"] = out["team"].astype(str).str.strip().str.title()
    out["workflow"] = out["workflow"].astype(str).str.strip()
    out["source"] = out["source"].astype(str).str.strip()
    out["notes"] = out["notes"].fillna("").astype(str).str.strip()

    numeric_cols = [
        "sessions", "completed", "accepted_output", "flagged_for_review",
        "avg_minutes_saved", "median_confidence", "user_rating",
    ]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # Explicit data-quality metadata. Hard exclusions are removed from baselines/evals.
    notes_lower = out["notes"].str.lower()
    out["hard_exclusion_reason"] = None
    for reason, pattern in HARD_EXCLUSION_PATTERNS.items():
        mask = notes_lower.str.contains(pattern, na=False)
        out.loc[mask, "hard_exclusion_reason"] = reason
    out["is_hard_excluded"] = out["hard_exclusion_reason"].notna()
    out["review_policy_changed"] = notes_lower.str.contains(REVIEW_POLICY_PATTERN, na=False)

    return out.sort_values(["date", "workflow", "source"]).reset_index(drop=True)


def _safe_rate(num: float, den: float) -> float:
    if den is None or pd.isna(den) or den <= 0:
        return np.nan
    return float(num) / float(den)


def aggregate_period(rows: pd.DataFrame) -> Dict[str, float]:
    """Aggregate one workflow/source over multiple daily summaries.

    Counts are pooled for rates. avg_minutes_saved is weighted by completed sessions
    because the data dictionary defines it per completed session. Ratings and model
    confidence remain simple averages of available daily summaries because the export
    does not provide rating/confidence sample counts.
    """
    if rows.empty:
        return {m: np.nan for m in (*HEALTH_METRICS, "median_confidence", "sessions")}

    sessions = rows["sessions"].sum(min_count=1)
    completed = rows["completed"].sum(min_count=1)
    accepted = rows["accepted_output"].sum(min_count=1)
    flagged = rows["flagged_for_review"].sum(min_count=1)

    valid_minutes = rows["avg_minutes_saved"].notna() & rows["completed"].notna() & (rows["completed"] > 0)
    if valid_minutes.any():
        weights = rows.loc[valid_minutes, "completed"].astype(float)
        minutes = float(np.average(rows.loc[valid_minutes, "avg_minutes_saved"].astype(float), weights=weights))
    else:
        minutes = np.nan

    return {
        "sessions": float(sessions) if not pd.isna(sessions) else np.nan,
        "completion_rate": _safe_rate(completed, sessions),
        "acceptance_rate": _safe_rate(accepted, completed),
        "review_rate": _safe_rate(flagged, completed),
        "avg_minutes_saved": minutes,
        "user_rating": float(rows["user_rating"].mean()) if rows["user_rating"].notna().any() else np.nan,
        "median_confidence": float(rows["median_confidence"].mean()) if rows["median_confidence"].notna().any() else np.nan,
    }


def _metric_delta(metric: str, baseline: float, current: float, thresholds: dict) -> Tuple[Optional[float], str]:
    if pd.isna(baseline) or pd.isna(current):
        return None, "unavailable"
    rule = thresholds[metric]
    if rule.get("relative"):
        if baseline == 0:
            return None, "unavailable"
        return (float(current) - float(baseline)) / abs(float(baseline)), "relative"
    return float(current) - float(baseline), "absolute"


def _health_signal(metric: str, baseline: float, current: float, comparable: bool = True, reason: Optional[str] = None) -> MetricSignal:
    delta, delta_kind = _metric_delta(metric, baseline, current, HEALTH_THRESHOLDS)
    if not comparable:
        return MetricSignal(metric, _none_if_nan(baseline), _none_if_nan(current), delta, delta_kind,
                            "not_comparable", "unknown", False, reason)
    if delta is None:
        return MetricSignal(metric, _none_if_nan(baseline), _none_if_nan(current), None, delta_kind,
                            "unavailable", "unknown", True, reason)

    rule = HEALTH_THRESHOLDS[metric]
    adverse = -delta if rule["better"] == "higher" else delta
    if adverse >= rule["critical"]:
        severity = "critical"
    elif adverse >= rule["watch"]:
        severity = "watch"
    else:
        severity = "stable"

    if delta == 0:
        direction = "flat"
    elif (delta > 0 and rule["better"] == "higher") or (delta < 0 and rule["better"] == "lower"):
        direction = "improving"
    else:
        direction = "degrading"

    return MetricSignal(metric, _none_if_nan(baseline), _none_if_nan(current), delta, delta_kind,
                        severity, direction, True, reason)


def _change_signal(metric: str, before: float, after: float, comparable: bool = True, reason: Optional[str] = None) -> MetricSignal:
    delta, delta_kind = _metric_delta(metric, before, after, CHANGE_THRESHOLDS)
    if not comparable:
        return MetricSignal(metric, _none_if_nan(before), _none_if_nan(after), delta, delta_kind,
                            "not_comparable", "unknown", False, reason)
    if delta is None:
        return MetricSignal(metric, _none_if_nan(before), _none_if_nan(after), None, delta_kind,
                            "unavailable", "unknown", True, reason)

    rule = CHANGE_THRESHOLDS[metric]
    signed = delta if rule["better"] == "higher" else -delta
    magnitude = abs(delta)
    if magnitude < rule["noise"]:
        severity = "noise"
        direction = "flat"
    elif magnitude >= rule["material"]:
        severity = "material"
        direction = "improving" if signed > 0 else "degrading"
    else:
        severity = "directional"
        direction = "improving" if signed > 0 else "degrading"

    return MetricSignal(metric, _none_if_nan(before), _none_if_nan(after), delta, delta_kind,
                        severity, direction, True, reason)


def _none_if_nan(value: float) -> Optional[float]:
    return None if value is None or pd.isna(value) else float(value)


def _group(df: pd.DataFrame, workflow: str, source: str) -> pd.DataFrame:
    return df[(df["workflow"] == workflow) & (df["source"] == source)].copy()


def _clean_rows(rows: pd.DataFrame) -> pd.DataFrame:
    return rows[~rows["is_hard_excluded"]].copy()


def _date_strings(rows: pd.DataFrame) -> List[str]:
    return sorted(rows["date"].dt.strftime("%Y-%m-%d").unique().tolist())


def evaluate_health(
    df: pd.DataFrame,
    workflow: str,
    source: str,
    current_date: str,
    baseline_days: int = 3,
) -> HealthResult:
    """Evaluate current operational health vs previous clean comparable days."""
    current_ts = pd.Timestamp(current_date)
    group = _group(df, workflow, source)
    current_all = group[group["date"] == current_ts]

    if current_all.empty:
        raise ValueError(f"No row for {workflow!r} / {source!r} on {current_date}.")

    caveats: List[str] = []
    excluded_current_rows = current_all[current_all["is_hard_excluded"]]
    current = _clean_rows(current_all)

    if not excluded_current_rows.empty:
        reasons = sorted(excluded_current_rows["hard_exclusion_reason"].dropna().unique().tolist())
        caveats.append("Excluded current observation(s): " + ", ".join(reasons))

    if current.empty:
        return HealthResult(
            workflow=workflow, source=source, date=current_date,
            status="data_caveat", baseline_dates=[], signals={}, caveats=caveats,
            confidence_divergence=False, excluded_current=True,
        )

    prior = _clean_rows(group[group["date"] < current_ts])
    prior_dates = sorted(prior["date"].drop_duplicates().tolist())[-baseline_days:]
    baseline_rows = prior[prior["date"].isin(prior_dates)]

    if len(prior_dates) < baseline_days:
        caveats.append(f"Only {len(prior_dates)} clean prior day(s); target baseline is {baseline_days}.")
    if len(prior_dates) < 2:
        return HealthResult(
            workflow=workflow, source=source, date=current_date,
            status="data_caveat",
            baseline_dates=[pd.Timestamp(x).strftime("%Y-%m-%d") for x in prior_dates],
            signals={}, caveats=caveats + ["Insufficient clean history for a reliable health baseline."],
            confidence_divergence=False, excluded_current=False,
        )

    baseline = aggregate_period(baseline_rows)
    now = aggregate_period(current)

    review_comparable = not bool(current["review_policy_changed"].any() or baseline_rows["review_policy_changed"].any())
    if not review_comparable:
        caveats.append("Review rate is not directly comparable because review policy changed in the current or baseline window.")

    signals: Dict[str, MetricSignal] = {}
    for metric in HEALTH_METRICS:
        comparable = review_comparable if metric == "review_rate" else True
        reason = "review policy changed" if metric == "review_rate" and not comparable else None
        signals[metric] = _health_signal(metric, baseline[metric], now[metric], comparable, reason)

    core_critical = sum(signals[m].severity == "critical" for m in CORE_METRICS)
    core_watch = sum(signals[m].severity == "watch" for m in CORE_METRICS)
    supporting_critical = sum(signals[m].severity == "critical" for m in SUPPORTING_METRICS)
    supporting_watch = sum(signals[m].severity == "watch" for m in SUPPORTING_METRICS)
    adverse_count = sum(signals[m].severity in {"watch", "critical"} for m in HEALTH_METRICS)
    any_core_adverse = any(signals[m].severity in {"watch", "critical"} for m in CORE_METRICS)

    if core_critical >= 1 or (adverse_count >= 3 and any_core_adverse):
        status = "degradation_warning"
    elif core_watch >= 1 or supporting_critical >= 1 or supporting_watch >= 2:
        status = "watch"
    else:
        status = "healthy"

    # Confidence is diagnostic only. Flag divergence only when confidence rises while
    # at least two human/operational outcomes (core metrics) deteriorate beyond watch thresholds.
    conf_base = baseline["median_confidence"]
    conf_now = now["median_confidence"]
    conf_rising = (not pd.isna(conf_base) and not pd.isna(conf_now) and conf_now > conf_base)
    core_degrading = sum(signals[m].severity in {"watch", "critical"} and signals[m].direction == "degrading" for m in CORE_METRICS)
    confidence_divergence = bool(conf_rising and core_degrading >= 2)

    if baseline_rows["user_rating"].isna().any():
        caveats.append("Baseline user rating is incomplete; the available daily ratings were used without imputation.")
    if pd.isna(now["user_rating"]):
        caveats.append("User rating is unavailable; remaining health signals were still evaluated.")
    if baseline_rows["median_confidence"].isna().any():
        caveats.append("Baseline model confidence is incomplete; confidence diagnostics use available values only.")
    if pd.isna(now["median_confidence"]):
        caveats.append("Median confidence is unavailable; diagnostic confidence checks were skipped.")

    return HealthResult(
        workflow=workflow, source=source, date=current_date, status=status,
        baseline_dates=[pd.Timestamp(x).strftime("%Y-%m-%d") for x in prior_dates],
        signals=signals, caveats=caveats, confidence_divergence=confidence_divergence,
    )


def evaluate_change(
    df: pd.DataFrame,
    workflow: str,
    source: str,
    change_date: str,
    pre_days: int = 3,
    post_days: int = 3,
    min_clean_days_each_side: int = 2,
) -> ChangeResult:
    """Evaluate whether a known change likely helped, hurt, or remains unclear.

    The change date is included in the post window. Hard-excluded rows are removed.
    A policy change that occurs mid-day on the change date makes causal attribution
    inconclusive because before/after traffic cannot be separated within that day.
    """
    change_ts = pd.Timestamp(change_date)
    group = _group(df, workflow, source)
    if group.empty:
        raise ValueError(f"No rows for {workflow!r} / {source!r}.")

    caveats: List[str] = []

    # A mid-day policy change on the change date is an attribution confound.
    change_day_all = group[group["date"] == change_ts]
    mid_day_policy_change = bool(change_day_all["review_policy_changed"].any())
    if mid_day_policy_change:
        caveats.append("The change occurred mid-day, so pre/post traffic cannot be separated cleanly for causal attribution.")

    clean = _clean_rows(group)
    excluded = group[group["is_hard_excluded"]]
    if not excluded.empty:
        caveats.append(f"Excluded {len(excluded)} hard-caveat row(s) from evaluation.")

    # Change evaluation uses fixed calendar windows so an excluded day is not silently
    # replaced by a later day that may contain a different product/policy regime.
    pre_start = change_ts - pd.Timedelta(days=pre_days)
    pre_end = change_ts - pd.Timedelta(days=1)
    post_start = change_ts
    post_end = change_ts + pd.Timedelta(days=post_days - 1)

    pre = clean[(clean["date"] >= pre_start) & (clean["date"] <= pre_end)]
    post = clean[(clean["date"] >= post_start) & (clean["date"] <= post_end)]
    pre_dates = sorted(pre["date"].drop_duplicates().tolist())
    post_dates = sorted(post["date"].drop_duplicates().tolist())

    if len(pre_dates) < min_clean_days_each_side or len(post_dates) < min_clean_days_each_side:
        caveats.append(
            f"Insufficient clean comparison window: {len(pre_dates)} pre day(s), "
            f"{len(post_dates)} post day(s); need at least {min_clean_days_each_side} each."
        )
        return ChangeResult(
            workflow, source, change_date, "inconclusive",
            [pd.Timestamp(x).strftime("%Y-%m-%d") for x in pre_dates],
            [pd.Timestamp(x).strftime("%Y-%m-%d") for x in post_dates],
            {}, caveats, False,
        )

    before = aggregate_period(pre)
    after = aggregate_period(post)

    review_comparable = not bool(pre["review_policy_changed"].any() or post["review_policy_changed"].any())
    if not review_comparable:
        caveats.append("Review rate is not directly comparable because review policy changed in the pre/post comparison window.")

    if pre["user_rating"].isna().any() or post["user_rating"].isna().any():
        caveats.append("User rating is incomplete in the comparison window; available daily ratings were used without imputation.")
    if pre["median_confidence"].isna().any() or post["median_confidence"].isna().any():
        caveats.append("Model confidence is incomplete in the comparison window; diagnostics use available values only.")

    signals: Dict[str, MetricSignal] = {}
    for metric in HEALTH_METRICS:
        comparable = review_comparable if metric == "review_rate" else True
        reason = "review policy changed" if metric == "review_rate" and not comparable else None
        signals[metric] = _change_signal(metric, before[metric], after[metric], comparable, reason)

    # If the change itself occurred mid-day, causal attribution is unsafe even though
    # the operational health monitor can still raise an alert.
    if mid_day_policy_change:
        verdict = "inconclusive"
    else:
        comparable_signals = [s for s in signals.values() if s.comparable and s.severity != "unavailable"]
        material_pos = [s for s in comparable_signals if s.severity == "material" and s.direction == "improving"]
        material_neg = [s for s in comparable_signals if s.severity == "material" and s.direction == "degrading"]
        directional_pos = [s for s in comparable_signals if s.severity in {"directional", "material"} and s.direction == "improving"]
        directional_neg = [s for s in comparable_signals if s.severity in {"directional", "material"} and s.direction == "degrading"]
        core_material_pos = [s for s in material_pos if s.metric in CORE_METRICS]
        core_material_neg = [s for s in material_neg if s.metric in CORE_METRICS]

        if not material_pos and not material_neg:
            verdict = "no_material_change"
        elif (
            core_material_pos
            and len(directional_pos) >= 3
            and not core_material_neg
            and len(directional_neg) <= 1
        ):
            verdict = "likely_improved"
        elif (
            core_material_neg
            and len(directional_neg) >= 3
            and not core_material_pos
            and len(directional_pos) <= 1
        ):
            verdict = "likely_degraded"
        else:
            verdict = "mixed_evidence"

    # Diagnostic confidence divergence for change windows.
    conf_before = before["median_confidence"]
    conf_after = after["median_confidence"]
    conf_rising = (not pd.isna(conf_before) and not pd.isna(conf_after) and conf_after > conf_before)
    core_directional_negative = sum(
        s.metric in CORE_METRICS and s.direction == "degrading" and s.severity in {"directional", "material"}
        for s in signals.values()
    )
    confidence_divergence = bool(conf_rising and core_directional_negative >= 2)

    return ChangeResult(
        workflow=workflow, source=source, change_date=change_date, verdict=verdict,
        pre_dates=[pd.Timestamp(x).strftime("%Y-%m-%d") for x in pre_dates],
        post_dates=[pd.Timestamp(x).strftime("%Y-%m-%d") for x in post_dates],
        signals=signals, caveats=caveats, confidence_divergence=confidence_divergence,
    )


def summarize_prompt_change(df: pd.DataFrame, change_date: str = "2026-08-04") -> pd.DataFrame:
    """Convenience table used to sanity-check the prompt-change case across groups."""
    groups = df[["workflow", "source"]].drop_duplicates().sort_values(["workflow", "source"])
    rows = []
    for rec in groups.itertuples(index=False):
        result = evaluate_change(df, rec.workflow, rec.source, change_date)
        rows.append({
            "workflow": rec.workflow,
            "source": rec.source,
            "verdict": result.verdict,
            "pre_dates": ", ".join(result.pre_dates),
            "post_dates": ", ".join(result.post_dates),
            "caveats": " | ".join(result.caveats),
        })
    return pd.DataFrame(rows)
